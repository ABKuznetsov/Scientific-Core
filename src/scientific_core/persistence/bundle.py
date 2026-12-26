"""Portable checkpoint plus streamed content. Single writer, local filesystem."""

from dataclasses import dataclass
import os
from pathlib import Path
from shutil import copyfileobj, rmtree
from tempfile import NamedTemporaryFile, mkdtemp
from zipfile import ZIP_STORED, ZipFile

from .. import platform_storage
from .json_codec import decode, encode
from .state import capture, external_refs, restore
from ..project import ProjectStore
from ..transport import DataResolver, FileResolver


def _member(ref):
    return "blobs/" + ref.fingerprint.sha256


def export_bundle(path, store: ProjectStore, resolver: DataResolver):
    """Atomically replace a bundle only after copying every referenced revision."""
    target = Path(path)
    snapshot = capture(store)
    with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        stage = Path(handle.name)
    try:
        with stage.open("wb") as stream:
            with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
                archive.writestr("checkpoint.json", encode(snapshot))
                for ref in external_refs(snapshot):
                    with resolver.open(ref) as source, archive.open(_member(ref), "w", force_zip64=True) as blob:
                        copyfileobj(source, blob, length=1024 * 1024)
            platform_storage.sync_file(stream)
        platform_storage.replace(stage, target)
    finally:
        stage.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class ImportedBundle:
    store: ProjectStore
    resolver: FileResolver


def import_bundle(path, directory) -> ImportedBundle:
    """Restore into a new resolver directory. No partial project is published."""
    destination = Path(directory)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    stage = Path(mkdtemp(dir=destination.parent))
    try:
        resolver = FileResolver(stage)
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or "checkpoint.json" not in names:
                raise ValueError("Invalid bundle member list.")
            snapshot = decode(archive.read("checkpoint.json"))
            refs = external_refs(snapshot)
            if set(names) != {"checkpoint.json", *(_member(ref) for ref in refs)}:
                raise ValueError("Bundle members do not match referenced content.")
            for ref in refs:
                member = archive.getinfo(_member(ref))
                if member.file_size != ref.size:
                    raise ValueError("Incorrect bundled content size.")
                with archive.open(member) as source:
                    resolver.put(source, expected=ref)
        store = restore(snapshot, resolver=resolver)
        stage.rename(destination)
    finally:
        if stage.exists():
            rmtree(stage)
    return ImportedBundle(store, FileResolver(destination))


def collect_unused(resolver, checkpoints, *, keep=(), delete=False):
    """Plan or remove orphan blobs from a dedicated, exclusively owned resolver."""
    if type(delete) is not bool:
        raise TypeError("Expected a boolean deletion flag.")
    live = {ref.fingerprint.sha256 for ref in keep}
    for snapshot in checkpoints:
        live.update(ref.fingerprint.sha256 for ref in external_refs(snapshot))
    if isinstance(resolver, FileResolver):
        # Admission of a new hold cannot race between the root check and unlink.
        with resolver._collection_lock:
            live.update(resolver._pins)
            return _collect(resolver, live, delete)
    return _collect(resolver, live, delete)


def _collect(resolver, live, delete):
    candidates = []
    for path in sorted(resolver.directory.iterdir()):
        name = path.name
        if (len(name) == 64 and all(c in "0123456789abcdef" for c in name)
                and name not in live and not path.is_symlink() and path.is_file()):
            candidates.append(name)
    if delete:
        for name in candidates:
            (resolver.directory / name).unlink()
    return tuple(candidates)
