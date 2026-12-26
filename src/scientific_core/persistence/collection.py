"""Reachability in a host-owned, quiescent physical chunk directory."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import re
from stat import S_ISREG

from .. import platform_storage
from ..data import ArrayCatalog, ArrayDraft
from ..project import ProjectConflict
from ..runtime.diagnostics import _phase
from ..transport.chunks import ChunkManifest, ChunkResolver, ChunkStore
from ..transport.disk import _checkpoint
from .journal import SessionJournal, _EXTERNAL, _validate_position, _verify_chain
from .project_file import ProjectFile, has_catalog


def _roots(journal):
    head = journal._checked_head(verify_catalog=True)
    _verify_chain(journal._root, head)
    live = set()
    resolver = journal.app.runtime.resolver
    if journal._embedded is not None:
        for ref, owner in resolver._locations.items():
            live.update(b.stored.fingerprint.sha256 for b in owner._manifest(ref).blocks)
    for ref in journal._committed_refs():
        _checkpoint()
        owner = resolver._resolve(ref) if isinstance(resolver, ArrayCatalog) else resolver
        owner.verify(ref)
        if isinstance(owner, ChunkResolver):
            live.update(b.stored.fingerprint.sha256 for b in owner._manifest(ref).blocks)
        else:
            # Legacy flat backups use one file named by the full raw digest.
            live.add(ref.fingerprint.sha256)
    return live


def _retained(keep):
    for root in keep:
        if type(root) is ChunkManifest:
            yield from root.blocks
        elif type(root) is ArrayDraft:
            # Finalization also needs all original blocks, even ones replaced by edits.
            yield from root._array._manifest.blocks
            yield from root._final_plan()[1]
        else:
            raise TypeError("Keep a chunk manifest or a live array draft.")


def _read_plan(plan):
    """Only take identities from the host. Paths always come from a fresh scan."""
    if type(plan) is not dict:
        raise TypeError("Expected a saved block collection plan.")
    names, stamps = plan.get("candidates"), plan.get("candidate_ids")
    if type(names) not in (tuple, list) or type(stamps) not in (tuple, list):
        raise ValueError("Missing block collection identities.")
    names, stamps = tuple(names), tuple(stamps)
    if len(names) != len(stamps):
        raise ValueError("Incomplete block collection identities.")
    for value in (plan.get("plan_id"), plan.get("position"), *names, *stamps):
        _validate_position(value)
    if tuple(sorted(set(names))) != names:
        raise ValueError("Invalid block collection order.")
    return dict(zip(names, stamps))


def _identity(info):
    fields = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino)
    return sha256(repr(fields).encode("ascii")).hexdigest()


def collect_unused_blocks(journal, store, *, backups, keep, delete, expected_plan, resume=None):
    original = None if resume is None else _read_plan(resume)
    if original is not None:
        expected_plan = resume["plan_id"]
        if resume["position"] != journal.position:
            raise ProjectConflict("Block collection belongs to another journal position.")
    if expected_plan is not None:
        _validate_position(expected_plan)
    if isinstance(backups, (str, bytes, Path)):
        raise TypeError("Pass a collection of backup paths.")
    if store is None and journal._embedded is not None:
        store = journal._embedded.resolver._store
    if type(store) is not ChunkStore or type(delete) is not bool:
        raise TypeError("Expected a dedicated file chunk store and boolean deletion flag.")
    folder = store.storage.directory
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Invalid block directory.")
    journal._require_clean_project(journal.app.lifecycle)
    roots = {journal._root}
    files = set()
    for entry in backups:
        path = Path(entry)
        if path.is_symlink():
            raise ValueError("Expected a backup, not a link.")
        path = path.resolve(strict=True)
        if path.is_dir():
            roots.add(path)
        elif path.is_file():
            files.add(path)
        else:
            raise ValueError("Invalid backup path.")
    with _phase("project_collect"), ExitStack() as stack:
        # One consistent lock order, but only one additional backup in memory.
        for path in sorted(roots | {p.parent for p in files} | {folder.resolve()}):
            stack.enter_context(platform_storage.journal_lock(path, timeout=journal.app.storage_timeout))
        proof = sha256(b"scientific-core/block-collection/2")

        def mark(*items):
            for value in items:
                proof.update(str(value).encode("utf-8", "surrogatepass") + b"\0")

        mark(folder.resolve(), journal._root, journal.position,
             journal._embedded.file_id if journal._embedded else "")
        live = {b.stored.fingerprint.sha256 for b in _retained(keep)}
        live.update(_roots(journal))
        for path in sorted(roots - {journal._root}):
            embedded = has_catalog(path) or (path / _EXTERNAL).exists()
            with SessionJournal._open_locked(
                    path, embedded=embedded, storage_timeout=journal.app.storage_timeout,
                    catalog_limit=journal._catalog_limit,
                    resolver=None if embedded else journal.app.runtime.resolver) as prior:
                live.update(_roots(prior))
                mark("backup", path, prior.position, prior._embedded.file_id if prior._embedded else "")
            del prior
        for path in sorted(files):
            with ProjectFile(path, catalog_limit=journal._catalog_limit) as project:
                project.verify()
                mark("file", path, project._index.file_id)
                live.update(b.fingerprint.sha256 for b in project._index.blocks)
            del project
        with store.storage._collection_lock:
            live.update(store.storage._pins)
            live.update(p.name for p in files if p.parent == folder.resolve())
            for name in sorted(live):
                mark("retained", name)
            candidates = {}
            size = 0
            for path in sorted(folder.iterdir()):
                _checkpoint()
                if path.name not in live and re.fullmatch("[0-9a-f]{64}", path.name):
                    info = path.lstat()
                    if original is not None and path.name in original and not S_ISREG(info.st_mode):
                        raise ProjectConflict("Block collection candidate replaced.")
                    if S_ISREG(info.st_mode):
                        stamp = _identity(info)
                        if original is not None and original.get(path.name) != stamp:
                            raise ProjectConflict("New or replaced block. Inspect a new plan.")
                        candidates[path.name] = stamp
                        size += info.st_size
            approved = candidates if original is None else original
            for name, stamp in approved.items():
                mark("candidate", name, stamp)
            _checkpoint()
            journal._require_clean_project(journal.app.lifecycle)
            plan_id = proof.hexdigest()
            if expected_plan is not None and plan_id != expected_plan:
                raise ProjectConflict("Block collection plan changed. Inspect a new plan.")
            if delete and (candidates or original is not None):
                with journal.app.lifecycle._guard():
                    journal._require_open()
                    try:
                        for name in candidates:
                            _checkpoint()
                            (folder / name).unlink()
                    finally:
                        # Also finish a lost acknowledgement after the last unlink.
                        platform_storage.sync_directory(folder)
            return dict(plan_id=plan_id, candidates=tuple(approved), candidate_ids=tuple(approved.values()),
                        already_removed=len(approved) - len(candidates), bytes=size,
                        deleted=len(candidates) if delete else 0,
                        backups=len(roots) - 1 + len(files), position=journal.position)
