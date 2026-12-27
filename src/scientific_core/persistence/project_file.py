"""A seekable snapshot of a complete journal and its content-addressed arrays."""
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
import errno
from hashlib import sha256
from itertools import islice
import os
from pathlib import Path
from sys import maxsize
from tempfile import TemporaryDirectory
from threading import RLock

from .. import platform_storage
from ..commands.checkpoint import _canonical
from ..data import (ArrayCatalog, ArrayDescriptor, ArraySource, GridSpec, ScientificAxis,
                    ScientificDataDescriptor)
from ..data.grids import _check_grids
from ..lifecycle import ScopeClosed
from ..project import ProjectConflict
from ..resources.storage import _admit
from ..revisions import ExternalSnapshot
from ..runtime.diagnostics import _phase
from ..transport import _copy_verified
from ..transport.cache import CachePolicy
from ..transport.chunks import ChunkManifest, ChunkRef, ChunkResolver, ChunkStore, _ref
from ..transport.disk import _checkpoint, _task_io
from ..transport.memory import _allocation, _hold_payload
from . import writing
from .catalog_io import Header, _PREFIX, _MAGIC, index_reader, read_manifests, check_limit
from . import catalog_segments
from .readers import Entry, check_header, stamp
from .journal import (JournalCommitUnknown, JournalInvalid, JournalPositionConflict,
                      SessionJournal, _EXTERNAL, _parse_head, _path, _validate_position)
from .json_codec import _read_ref, _ref as _revision
from .storage import DirectorySyncError, _destination, _staging, _write_atomic

_MAX_BLOCK = 64 << 20
_CATALOG = "catalog-v1"
_BLOCKS = "blocks-v1"


def _declaration(source):
    d, s = source.descriptor, source.semantics
    axes = None if s is None else [s.quantity, s.unit, [
        [a.quantity, a.unit, a.direction] for a in s.axes], s.coordinate_system]
    if s and (s.scale or s.uncertainty or any(a.scale for a in s.axes)):
        axes.append([s.scale, s.uncertainty, [a.scale for a in s.axes]])
    row = [_revision(source.ref), d.content.fingerprint.sha256, d.shape,
           d.dtype, d.item_size, d.order, d.byte_order, axes]
    g = source.grid
    if g is not None:
        row.append([[_revision(r) for r in g.coordinates],
                    *(_revision(r) if r is not None else None for r in (g.missing, g.uncertainty, g.unknown))])
    return row


def _source(row, resolver, objects):
    ref, digest, shape, dtype, width, order, endian, labels, *extension = row
    desc = ArrayDescriptor(objects[digest], tuple(shape), dtype, width, order, endian)
    semantics = None
    if labels is not None:
        quantity, unit, axes, system, *extra = labels
        scale, uncertainty, scales = extra[0] if extra else (None, None, [None] * len(axes))
        directions = tuple(ScientificAxis(*a, scale=s) for a, s in zip(axes, scales, strict=True))
        semantics = ScientificDataDescriptor(quantity, unit, directions, system,
                                             scale=scale, uncertainty=uncertainty)
    grid = None
    if extension:
        (links,) = extension
        coords, mask, errors, unknown = links
        grid = GridSpec(tuple(_read_ref(r, 7) for r in coords),
                        missing=None if mask is None else _read_ref(mask, 7),
                        uncertainty=None if errors is None else _read_ref(errors, 7),
                        unknown=None if unknown is None else _read_ref(unknown, 7))
    return ArraySource(_read_ref(ref, 7), resolver, desc, semantics=semantics, grid=grid)


def _read_index(stream, store, limit=None):
    check_limit(limit)
    try:
        blocks = {}
        with index_reader(stream, limit) as (reader, file_id, start):
            reader.expect("[[")
            head = reader.value().encode("ascii")
            generation, count, chain = _parse_head(head)
            reader.expect(",")
            lengths = tuple(reader.rows())
            reader.expect("]")
            if len(lengths) != count + 1 or any(type(n) is not int or not 0 < n <= maxsize for n in lengths):
                raise ValueError("Invalid segment lengths.")
            reader.expect(",")
            manifests = tuple(read_manifests(reader, store, blocks))
            objects = {m.logical.fingerprint.sha256: m.logical for m in manifests}
            if len(objects) != len(manifests):
                raise ValueError("Duplicate logical object.")
            resolver = ChunkResolver(store, manifests)
            catalog = ArrayCatalog()
            catalog._locations.update(dict.fromkeys(objects.values(), resolver))
            reader.expect(",")
            for row in reader.rows():
                catalog.add(_source(row, resolver, objects))
            reader.expect("]")
        _check_grids(catalog._sources.values())
        canonical = Header(head, lengths, manifests, catalog._sources.values(), _declaration)
        if canonical.digest.hex() != file_id or canonical.size != start:
            raise ValueError("Noncanonical index or repeated revision.")
        return _Index(file_id, head, generation, chain, lengths, manifests,
                      tuple(block.stored for block in blocks.values()), catalog, resolver, start, len(catalog._sources),
                      canonical.manifest_end)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, OverflowError) as exc:
        raise JournalInvalid("Malformed project index.") from exc


@dataclass(frozen=True)
class _Index:
    file_id: str
    head: bytes
    generation: str
    chain: str
    lengths: tuple
    manifests: tuple
    blocks: tuple
    catalog: ArrayCatalog
    resolver: ChunkResolver
    start: int
    declarations: int
    manifest_end: int
    parts: tuple = ()

    @property
    def position(self):
        return sha256(self.head).hexdigest()

    def report(self):
        size = sum(b.size for b in self.blocks)
        return dict(file_id=self.file_id, position=self.position, segments=len(self.lengths), catalog_bytes=self.start,
                    arrays=self.declarations, objects=len(self.manifests),
                    blocks=len(self.blocks), stored_bytes=size,
                    logical_bytes=sum(m.logical.size for m in self.manifests),
                    file_bytes=self.start + sum(self.lengths) + size)


class _PackedStore(ChunkStore):
    """No extraction or decoded cache. Every range read checks the stored bytes."""
    def __init__(self, stream, budget):
        self._configure(_MAX_BLOCK, maxsize, maxsize, 0, budget)
        self.reader = stream
        self.offsets = {}

    def _physical(self, block):
        return platform_storage.read_at(self.reader, block.stored.size, self.offsets[block.stored])


def _write(stream, data):
    if stream.write(data) != len(data):
        raise OSError("Incomplete project write.")


def _copy(stream, size, output=None, digest=None):
    window = min(size, 65536)
    if (task := _allocation.get()) is not None:
        window = min(window, max(1, task.available))
    with _hold_payload(None, window):
        while size:
            _checkpoint()
            data = stream.read(min(window, size))
            if not data:
                raise JournalInvalid("Truncated project data.")
            if digest is not None:
                digest.update(data)
            if output is not None:
                _write(output, data)
            size -= len(data)
            del data


class ProjectFile:
    """Host-owned, read-only file. Opening authenticates no producer and replays no commands."""

    def __init__(self, path, *, expected_id=None, memory_budget=None, catalog_limit=None, _pool=None):
        self._lock = RLock()
        self._pool = _pool
        self._entry = None
        self._path = Path(path).absolute()
        self._stream = self._path.open("rb", buffering=0)
        with self._lock:
            try:
                self._load(expected_id, memory_budget, catalog_limit)
            except BaseException:
                self.close()
                raise

    def _load(self, expected_id, memory_budget, catalog_limit):
        if expected_id is not None:
            _validate_position(expected_id)
        self._stream.seek(0)
        store = _PackedStore(self._stream, memory_budget)
        if self._pool is not None:
            self._entry = self._pool._join(self, expected_id, catalog_limit)
            self._index = self._entry.index
            template = self._index.resolver
            store.offsets = template._store.offsets
            self._resolver = ChunkResolver(store, ())
            self._resolver._manifests = template._manifests
            return
        origin = stamp(self._stream)
        self._index = index = _read_index(self._stream, store, catalog_limit)
        if expected_id is not None and expected_id != index.file_id:
            raise JournalPositionConflict("Unexpected project file identity.")
        self._offsets(index, store)
        self._resolver = index.resolver
        self._entry = Entry(index, origin + (bytes.fromhex(index.file_id),))

    def _offsets(self, index, store):
        offset = index.start + sum(index.lengths)
        for ref in index.blocks:
            store.offsets[ref] = offset
            offset += ref.size
        if self._stream.seek(0, os.SEEK_END) != offset:
            raise JournalInvalid("Truncated or trailing project data.")

    def _check(self):
        if self._stream.closed:
            raise ScopeClosed("Project file is closed.")

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            try:
                self._stream.close()
            finally:
                if self._entry is not None:
                    if self._pool is not None:
                        self._pool._leave(self, self._entry)
                    elif self._entry.history_bytes:
                        self._resolver._store._budget._release(self._entry.history_bytes)
                self._entry = self._pool = self._index = self._resolver = None

    def info(self):
        """Index summary only. Use verify() for a full payload audit."""
        with self._lock:
            self._check()
            return self._index.report()

    def arrays(self):
        """List revision, layout and optional semantics without reading payload."""
        with self._lock:
            self._check()
            return tuple((s.ref, s.descriptor, s.semantics) for s in self._index.catalog._sources.values())

    def grid(self, ref):
        """Return the optional grid links without materializing any vectors."""
        with self._lock:
            self._check()
            return self._index.catalog.source(ref).grid

    def read_array(self, ref, region, *, max_output_bytes=64 << 20):
        """Read the requested physical blocks, checking both representations."""
        with self._lock, _phase("project_window"):
            self._check()
            source = self._index.catalog.source(ref)
            view = self._resolver.array(source.descriptor, max_output_bytes=max_output_bytes)
            return view.read(region, policy=CachePolicy.BYPASS)

    def _history(self, context=None):
        from .history_index import acquire
        self._check()
        return acquire(self._stream, self._entry, self._pool, self._resolver._store._budget, context)

    def index_history(self):
        """Scan and verify the journal chain. Retain only page offsets and checksums."""
        with self._lock, self._history() as (total, pages):
            return dict(commands=total, pages=len(pages), file_id=self._index.file_id)

    def index_history_async(self, queue, task_id, *, memory_bytes=512 << 10, result_reserve_bytes=None):
        """Use a second descriptor in this pool so window reads can continue."""
        from ..tasks import TaskManager
        with self._lock:
            self._check()
            pool, path, key = self._pool, self._path, self._entry.key
            if (pool is None or not isinstance(queue, TaskManager) or queue._group is None
                    or pool._group not in queue._group._path):
                raise ValueError("Use a reader pool and a queue under the same resource group.")
            if type(memory_bytes) is not int or memory_bytes < 1536:
                raise ValueError("History indexing needs at least 1536 bytes.")
            if queue._result_bytes is not None and queue._result_size is None:
                raise ValueError("A bounded scan queue needs result_size for the index report.")
            # Waiting cannot free the file index this very task needs.
            if memory_bytes + self._entry.size > pool._group.limits.memory_bytes:
                raise MemoryError("Index and background scan cannot fit together.")

        def scan(context):
            context.checkpoint()
            with pool.open(path, expected_id=key[-1].hex()) as other, other._lock:
                other._check()
                if other._entry.key != key:
                    raise JournalPositionConflict("History generation changed before dispatch.")
                with other._history(context) as (total, pages):
                    return dict(commands=total, pages=len(pages), file_id=other._index.file_id)

        return queue.submit(task_id, scan, memory_bytes=memory_bytes, workload="background",
                            result_reserve_bytes=result_reserve_bytes)

    def history_window(self, project_id=None, *, before=None, limit=100):
        """Read summaries from verified pages, with global offsets local to this file."""
        from ..identity.keys import _check_identifier
        from .history_index import window
        if project_id is not None:
            _check_identifier(project_id, "Project ID")
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("Expected a page size between 1 and 10000.")
        with self._lock, self._history() as history:
            return window(self._stream, self._entry, history, self._resolver._store._budget,
                          project_id, before, limit)

    def _segments(self, directory=None):
        index = self._index
        self._stream.seek(index.start)
        previous = b""
        for i, size in enumerate(index.lengths):
            digest = sha256(previous)
            target = nullcontext() if directory is None else _path(
                directory, index.generation, i).open("xb", buffering=0)
            with target as output:
                _copy(self._stream, size, output, digest)
                if output is not None:
                    platform_storage.sync_file(output)
            previous = digest.digest()
        if previous.hex() != index.chain:
            raise JournalInvalid("Project journal checksum mismatch.")

    def verify_array(self, ref):
        """Audit one full array and its grid vectors without replaying the journal."""
        from .block_audit import verify_many
        with self._lock, _phase("project_verify_array"):
            self._check()
            index = self._index
            source = index.catalog.source(ref)
            before = stamp(self._stream)
            check_header(self._stream, index, self._resolver._store._budget if self._pool else None)
            if self._stream.seek(0, os.SEEK_END) != index.report()["file_bytes"]:
                raise JournalInvalid("Project file size changed.")
            dependencies = source.grid.references if source.grid is not None else ()
            contents = dict.fromkeys(index.catalog.source(r).descriptor.content for r in (ref, *dependencies))
            try:
                report = verify_many(index, contents, resolver=self._resolver)
            except ValueError as exc:
                raise JournalInvalid("Invalid array or dependent block.") from exc
            if stamp(self._stream) != before:
                raise JournalInvalid("Project file changed during array verification.")
            return report

    def verify(self):
        """Check current index, segment chain, block contents and logical object order."""
        with self._lock, _phase("project_verify"):
            self._check()
            index = self._index
            before = stamp(self._stream)
            check_header(self._stream, index, self._resolver._store._budget if self._pool else None)
            if self._stream.seek(0, os.SEEK_END) != index.report()["file_bytes"]:
                raise JournalInvalid("Project file size changed.")
            self._segments()
            _verify_objects(index, self._resolver)
            if stamp(self._stream) != before:
                raise JournalInvalid("Project file changed during verification.")
            return index.report()


def _verify_objects(index, resolver=None):
    from .block_audit import verify_many
    try:
        verify_many(index, resolver=resolver)
    except ValueError as exc:
        raise JournalInvalid("Invalid project block or object.") from exc


def _raw_manifest(resolver, ref, emit=None):
    """Import a legacy, unchunked byte stream with the resolver's bounded copy path."""
    blocks = []

    def add(payload):
        stored = _ref(sha256(payload).hexdigest(), len(payload))
        blocks.append(ChunkRef(stored, stored, "raw"))
        if emit is not None:
            emit(stored, payload)

    _copy_verified(resolver, ref, add)
    return ChunkManifest(ref, tuple(blocks))


def _committed_arrays(journal, arrays=()):
    resolver = journal.app.runtime.resolver
    known = resolver._sources if isinstance(resolver, ArrayCatalog) else {}
    supplied = {}
    for source in arrays:
        if type(source) is not ArraySource or source.ref in supplied:
            raise ValueError("Expected unique array declarations.")
        supplied[source.ref] = source
    sources = []
    revisions = journal.app.store.revisions._revisions
    for rev in islice(revisions.values(), journal._stamp[1]):
        source = supplied.pop(rev.ref, known.get(rev.ref))
        if source is None:
            continue
        if (not isinstance(rev.snapshot, ExternalSnapshot)
                or source.descriptor.content != rev.snapshot.content
                or source != known.get(rev.ref, source)):
            raise ValueError("Array declaration disagrees with the revision.")
        sources.append(source)
    if supplied:
        raise ValueError("Uncommitted array revision.")
    _check_grids(sources)
    return sources


def _catalog_identity(sources):
    """Pin logical declarations independently of block codecs and journal compaction."""
    if not sources:
        return None
    digest = sha256(b"scientific-core/array-catalog/1")
    for source in sorted(sources, key=lambda s: _canonical(_revision(s.ref))):
        _checkpoint()
        digest.update(_canonical(_declaration(source)))
    return digest.hexdigest()


def _inventory(journal, arrays):
    resolver = journal.app.runtime.resolver
    sources = _committed_arrays(journal, arrays)
    declarations = {source.ref: source.descriptor.shape for source in sources}
    provenance = journal.app.store.provenance
    shapes = provenance._array_shapes
    if len(provenance._runs) != journal._stamp[2]:
        # Journal backup deliberately excludes unflushed commands and their maps.
        from ..provenance.values import _validate_maps
        shapes = {}
        for run in islice(provenance._runs.values(), journal._stamp[2]):
            shapes.update(_validate_maps(run))
    for ref, shape in shapes.items():
        if declarations.get(ref) != shape:
            raise ValueError("Portable value mappings require matching array declarations.")
    items = []
    for ref in journal._committed_refs():
        _checkpoint()
        owner = resolver._resolve(ref) if isinstance(resolver, ArrayCatalog) else resolver
        if isinstance(owner, ChunkResolver):
            manifest = owner._manifest(ref)
            store = owner._store
            store._validate(manifest)
            for block in manifest.blocks:
                store._validate_block(block)
                if block.logical.size > _MAX_BLOCK:
                    raise ValueError("Block exceeds the project format limit.")
        else:
            manifest = _raw_manifest(owner, ref)
            store = None
        items.append((manifest, store))
    return items, sources


def _emit_blocks(write, items, resolver):
    written = set()

    def emit(ref, payload):
        if ref not in written:
            write(ref, payload)
            written.add(ref)

    for manifest, store in items:
        if store is None:
            if _raw_manifest(resolver, manifest.logical, emit) != manifest:
                raise ValueError("Inconsistent external stream during export.")
            continue
        for block in manifest.blocks:
            _checkpoint()
            if block.stored not in written:
                with _hold_payload(store._budget, block.stored.size + 1):
                    emit(block.stored, store._checked_physical(block))


def _check_destination(path, replace_id):
    if path.is_symlink():
        raise FileExistsError(path)
    if replace_id is None:
        if path.exists():
            raise FileExistsError(path)
    else:
        with ProjectFile(path, expected_id=replace_id):
            pass


def save_project_file(journal, path, *, arrays, replace_id, storage_budget):
    target = _destination(path)
    if target.is_relative_to(journal._root):
        raise ValueError("Save outside the working journal.")
    if storage_budget is None:
        storage_budget = writing.budget_for(journal.app)
    with _phase("project_export"), journal._locked(target.parent):
        journal._require_clean_project(journal.app.lifecycle)
        head = journal._checked_head()
        _check_destination(target, replace_id)
        generation, count, _ = _parse_head(head)
        paths = [_path(journal._root, generation, i) for i in range(count + 1)]
        lengths = [p.stat().st_size for p in paths]
        items, sources = _inventory(journal, arrays)
        header = Header(head, lengths, (m for m, _ in items), sources, _declaration)
        size = header.size + sum(lengths) + sum(
            ref.size for ref in {b.stored for m, _ in items for b in m.blocks})
        file_id = header.digest.hex()

        def publish(stage, destination):
            _check_destination(destination, replace_id)
            _checkpoint()
            journal._require_clean_project(journal.app.lifecycle)
            journal._checked_head()
            journal._publish(stage, destination)

        try:
            with _admit(storage_budget, target.parent, size), _staging(
                    target, True, publish=publish) as stream:
                header.write(stream)
                for source, length in zip(paths, lengths):
                    with source.open("rb", buffering=0) as segment:
                        _copy(segment, length, stream)
                        if segment.read(1):
                            raise JournalInvalid("Journal changed during export.")
                _emit_blocks(lambda ref, data: _write(stream, data), items, journal.app.runtime.resolver)
                platform_storage.sync_file(stream)
                with ProjectFile(stream.name, expected_id=file_id) as staged:
                    report = staged.verify()
        except DirectorySyncError as exc:
            raise JournalCommitUnknown(None, operation="project_export",
                                       position=journal.position, cause=exc) from exc
        return report


def has_catalog(root):
    return (root / _CATALOG).exists() or (root / _CATALOG).is_symlink()


def _plan_array_backup(journal, head, lengths):
    """Use the portable index but stream directly to a private directory."""
    if not isinstance(journal.app.runtime.resolver, ArrayCatalog):
        return None
    items, sources = _inventory(journal, ())
    header = Header(head, lengths, (m for m, _ in items), sources, _declaration)
    size = header.size + sum(b.size for b in {b.stored for m, _ in items for b in m.blocks})
    return _ArrayBackup(header, items, size, _catalog_identity(sources), len(sources))


@dataclass(frozen=True)
class _ArrayBackup:
    header: Header
    items: list
    size: int
    catalog_id: str | None
    arrays: int

    def copy(self, root, resolver):
        folder = root / _BLOCKS
        folder.mkdir()

        def write(ref, payload):
            with (folder / ref.fingerprint.sha256).open("xb", buffering=0) as output:
                _write(output, payload)
                platform_storage.sync_file(output)

        _emit_blocks(write, self.items, resolver)
        platform_storage.sync_directory(folder)
        with (root / _CATALOG).open("xb", buffering=0) as stream:
            self.header.write(stream)
            platform_storage.sync_file(stream)
        index = embedded_catalog(root, None)
        if index.file_id != self.header.digest.hex():
            raise JournalInvalid("Backup catalog changed during staging.")
        _verify_objects(index)


def check_catalog(root, index, *, verify=False):
    path = root / _CATALOG
    if path.is_symlink():
        raise JournalInvalid("Linked project catalog.")
    with path.open("rb") as stream:
        if index.parts:
            return catalog_segments.check(root, stream, index, verify)
        prefix = stream.read(_PREFIX.size)
        if len(prefix) != _PREFIX.size or _PREFIX.unpack(prefix)[2].hex() != index.file_id:
            raise ProjectConflict("Reopen the changed project catalog.")
        magic, size, expected = _PREFIX.unpack(prefix)
        if (magic != _MAGIC or size + _PREFIX.size != index.start
                or os.fstat(stream.fileno()).st_size != index.start):
            raise JournalInvalid("Invalid embedded project header.")
        if verify:
            digest = sha256()
            _copy(stream, size, digest=digest)
            if stream.read(1) or digest.digest() != expected:
                raise JournalInvalid("Invalid embedded project index.")


def embedded_catalog(root, storage_budget, limit=None):
    folder, path = root / _BLOCKS, root / _CATALOG
    if (folder.is_symlink() or not folder.is_dir() or path.is_symlink()
            or not path.is_file() or (root / _EXTERNAL).exists()):
        raise JournalInvalid("Invalid embedded project layout.")
    store = ChunkStore(folder, max_block=_MAX_BLOCK, max_total=maxsize,
                       max_blocks=maxsize, storage_budget=storage_budget)
    with path.open("rb") as stream:
        segmented = stream.read(8) == catalog_segments.MAGIC
        stream.seek(0)
        index = (catalog_segments.load(root, stream, store, limit) if segmented else
                 _read_index(stream, store, limit))
        if stream.read(1):
            raise JournalInvalid("Trailing project metadata.")
    for block in index.blocks:
        if (folder / block.fingerprint.sha256).is_symlink():
            raise JournalInvalid("Linked block in embedded project.")
    return index


def _check_inventory(app, index, *, exact):
    from .state import _external_refs
    revisions = app.store.revisions._revisions
    refs = set(_external_refs(revisions.values()))
    if exact and (refs != {m.logical for m in index.manifests}
                  or index.declarations != len(index.catalog._sources)):
        raise JournalInvalid("Project contents and index disagree.")
    # A crash can publish additional content before the referencing HEAD. Hide
    # such entries on reopen. Only the authoritative history can select them.
    for ref, source in tuple(index.catalog._sources.items()):
        rev = revisions.get(ref)
        if rev is None and not exact:
            del index.catalog._sources[ref]
            continue
        if (rev is None or not isinstance(rev.snapshot, ExternalSnapshot)
                or rev.snapshot.content != source.descriptor.content):
            raise JournalInvalid("Array metadata does not match the project.")
    for content in index.catalog._locations.keys() - refs:
        del index.catalog._locations[content]


def stage_array(journal, ref, descriptor, manifest, semantics, grid):
    store = journal.array_store()
    if type(manifest) is not ChunkManifest or type(descriptor) is not ArrayDescriptor:
        raise TypeError("Expected a descriptor and a finalized chunk manifest.")
    if descriptor.content != manifest.logical:
        raise ValueError("Array and manifest do not match.")
    catalog = journal._embedded.catalog
    if ref in journal.app.store.revisions._revisions:
        raise ProjectConflict("An existing revision cannot be redeclared.")
    owner = catalog._locations.get(manifest.logical)
    if owner is None:
        owner = ChunkResolver(store, [manifest])
    elif owner._manifest(manifest.logical) != manifest:
        raise ValueError("Logical content already has a different representation.")
    source = ArraySource(ref, owner, descriptor, semantics=semantics, grid=grid)
    owner.verify(manifest.logical)
    with journal.app.lifecycle._guard():
        journal._require_open()
        catalog.add(source)
    return source


def sync_catalog(journal, pending, budget, *, repack=None):
    """Publish the index before its referencing HEAD, never promote staged-only rows."""
    from itertools import chain
    from .state import _external_refs
    from ..data.grids import _check_grid_revisions

    index = journal._embedded
    catalog = index.catalog
    segmented = bool(index.parts) if repack is None else repack
    revisions = journal.app.store.revisions._revisions
    count = len(revisions) - journal._stamp[1]
    if count < 0:
        raise ProjectConflict("Project history shrank.")
    # Reversed iteration avoids walking the whole committed prefix for a tiny flush.
    tail = tuple(islice(reversed(revisions.values()), count))
    added = {r.ref: r for r in chain(reversed(tail), pending)}
    new_contents = tuple(_external_refs(added.values()))
    sources = []
    for rev in added.values():
        source = catalog._sources.get(rev.ref)
        if source is not None:
            if (not isinstance(rev.snapshot, ExternalSnapshot)
                    or source.descriptor.content != rev.snapshot.content):
                raise ValueError("Array declaration disagrees with the revision.")
            sources.append(source)

    # ArrayCatalog.add is append-only. Unexpected extra rows include drafts or
    # a declaration supplied later for a previously opaque external revision.
    append = (repack is None and not journal._catalog_dirty
              and index.declarations + len(sources) == len(catalog._sources))
    if append and not new_contents:
        journal._catalog_skips += 1
        return
    store = journal.array_store()
    durable = set(index.blocks) if append else set()
    for content in new_contents:
        owner = catalog._resolve(content)
        if owner._store is not store:
            raise ValueError("Register new arrays in the embedded store.")
        owner.verify(content)
        for block in owner._manifest(content).blocks:
            _checkpoint()
            if block.stored in durable:
                continue
            path = store.storage.directory / block.stored.fingerprint.sha256
            if path.is_symlink():
                raise JournalInvalid("Linked block in embedded project.")
            with path.open("r+b") as output:
                platform_storage.sync_file(output)
            durable.add(block.stored)
    if new_contents:
        platform_storage.sync_directory(store.storage.directory)

    if append:
        _check_grid_revisions(catalog, added, revisions)
        known = {m.logical.fingerprint: m.logical.size for m in index.manifests}
        manifests = []
        for content in new_contents:
            size = known.get(content.fingerprint)
            if size is None:
                manifests.append(catalog._resolve(content)._manifest(content))
            elif size != content.size:
                raise ValueError("Inconsistent external content sizes.")
        if not manifests and not sources:
            journal._catalog_skips += 1
            return
    if append and segmented:
        header = Header(None, (), manifests, sources, _declaration)
        if not catalog_segments.can_extend(index, header, journal._catalog_limit):
            append = False
    if not append:
        # An interrupted publication can leave an index ahead of HEAD. Rebuild
        # strictly from committed history plus this command, excluding orphans.
        manifests = [catalog._resolve(c)._manifest(c)
                     for c in _external_refs(chain(revisions.values(), pending))]
        sources = []
        for rev in chain(revisions.values(), pending):
            source = catalog._sources.get(rev.ref)
            if source is not None:
                if (not isinstance(rev.snapshot, ExternalSnapshot)
                        or source.descriptor.content != rev.snapshot.content):
                    raise ValueError("Array declaration disagrees with the revision.")
                sources.append(source)
        _check_grids(sources)
        durable.update(b.stored for m in manifests for b in m.blocks)

    if not (append and segmented):
        header = Header(index.head, index.lengths, manifests, sources, _declaration,
                        previous=index if append else None, limit=journal._catalog_limit)
        if not segmented and not index.parts and header.digest is not None and header.digest.hex() == index.file_id:
            return
    target = journal._root / _CATALOG
    updated = replace(index, start=header.size, parts=(), manifest_end=header.manifest_end,
                      blocks=tuple(durable), manifests=(index.manifests if append else ()) + tuple(manifests),
                      declarations=(index.declarations if append else 0) + len(sources))
    if repack is None and (index.parts or segmented):
        check_catalog(journal._root, index, verify=True)
    if segmented:
        updated, written = catalog_segments.publish(journal, header, updated, target, budget, append)
    else:
        with _admit(budget, journal._root, header.size), _staging(
                target, True, buffering=0, publish=journal._publish) as stream:
            with target.open("rb", buffering=0) if append else nullcontext() as old:
                header.write(stream, old)
            header.verify_stage(stream)
            updated = replace(updated, file_id=header.digest.hex())
        written = header.size
    journal._embedded = updated
    journal._catalog_dirty = repack is None  # Cleared by _saved after the corresponding HEAD.
    journal._catalog_writes += 1
    journal._catalog_written_bytes += written
    journal._catalog_encoded_manifests += len(manifests)
    journal._catalog_encoded_arrays += len(sources)
    if append:
        journal._catalog_appends += 1
        if not segmented:
            journal._catalog_reused_bytes += index.start - _PREFIX.size
    if index.parts and not append:
        # The new marker and its directory entry are already durable.
        retired = set(index.parts).difference(updated.parts)
        try:
            for key, _ in retired:
                catalog_segments._path(journal._root, key).unlink(missing_ok=True)
            if retired:
                platform_storage.sync_directory(journal._root)
        except OSError:
            journal._cleanup_pending = True


def _unpack(project, directory, inline_limit, storage_timeout, catalog_limit):
    index = project._index
    project._segments(directory)
    folder = directory / _BLOCKS
    folder.mkdir()
    for block in index.blocks:
        _checkpoint()
        digest = sha256()
        with (folder / block.fingerprint.sha256).open("xb", buffering=0) as output:
            _copy(project._stream, block.size, output, digest)
            if digest.hexdigest() != block.fingerprint.sha256:
                raise JournalInvalid("Corrupt physical block.")
            platform_storage.sync_file(output)
    if project._stream.read(1):
        raise JournalInvalid("Unexpected trailing project data.")
    platform_storage.sync_directory(folder)
    project._stream.seek(0)
    with (directory / _CATALOG).open("xb", buffering=0) as output:
        _copy(project._stream, index.start, output)
        platform_storage.sync_file(output)
    _write_atomic(directory / "HEAD", index.head, sync_directory=True, verify=True)
    # Only pins are needed for readback. Release the source index first.
    position, file_id = index.position, index.file_id
    project.close()
    del index
    # Replay the exact staged bytes. No registry callbacks or external resolvers.
    with SessionJournal.open(directory, embedded=True, expected_position=position, catalog_limit=catalog_limit,
                             inline_limit=inline_limit, storage_timeout=storage_timeout,
                             cleanup=False) as restored:
        _check_inventory(restored.app, restored._embedded, exact=True)
        if restored._embedded.file_id != file_id:
            raise JournalInvalid("Project catalog changed during recovery.")


@contextmanager
def _choose(path, backup, expected_id, catalog_limit):
    with ExitStack() as stack:
        if backup is None:
            yield stack.enter_context(ProjectFile(path, expected_id=expected_id, catalog_limit=catalog_limit)), None
            return
        _validate_position(expected_id)
        reason = None
        try:
            project = stack.enter_context(ProjectFile(path, expected_id=expected_id, catalog_limit=catalog_limit))
            project.verify()
        except JournalInvalid:
            reason = "journal.invalid"
        except FileNotFoundError:
            reason = "storage.missing"
        except OSError as exc:
            if exc.errno not in (errno.EIO, errno.ENODEV, errno.ENXIO):
                raise
            reason = "storage.device"
        if reason is not None:
            stack.close()
            project = stack.enter_context(ProjectFile(backup, expected_id=expected_id, catalog_limit=catalog_limit))
        yield project, reason


def _confirm_restore(destination, expected_id, inline_limit, storage_timeout, catalog_limit):
    """Prove the published copy under its own lock, even if the source is gone."""
    if (destination.is_symlink() or not destination.is_dir() or not has_catalog(destination)
            or not (destination / "HEAD").is_file() or (destination / "HEAD").is_symlink()):
        raise FileExistsError(destination)
    with platform_storage.journal_lock(destination, timeout=storage_timeout):
        try:
            owner = SessionJournal._open_locked(destination, embedded=True, cleanup=False,
                        inline_limit=inline_limit, storage_timeout=storage_timeout, catalog_limit=catalog_limit)
        except ProjectConflict:
            raise
        except (ValueError, KeyError, IndexError, AttributeError) as error:
            raise JournalInvalid("Restored project failed verification.") from error
        with owner as journal:
            index = journal._embedded
            if index is None or index.file_id != expected_id or index.head != journal._head:
                raise JournalPositionConflict("Restored project differs from the requested snapshot.")
            _check_inventory(journal.app, index, exact=True)
            report = index.report()
            _checkpoint()
        # A previous attempt may have lost the directory sync after the move.
        try:
            platform_storage.sync_directory(destination.parent)
        except OSError as exc:
            raise JournalCommitUnknown(None, operation="project_restore",
                                       position=report["position"], cause=exc) from exc
    return dict(report, source="existing", primary_error=None, embedded=True)


def restore_project_file(path, target, *, expected_id, backup, inline_limit, storage_budget, storage_timeout,
                         catalog_limit=None, resume=False):
    check_limit(catalog_limit)
    destination = _destination(target)
    if type(resume) is not bool:
        raise TypeError("Expected a boolean resume flag.")
    if resume:
        _validate_position(expected_id)
    job = _task_io.get()
    if job is not None and job.storage_budget is not None:
        if storage_budget is not None and storage_budget is not job.storage_budget:
            raise ValueError("Conflicting storage budgets for project recovery.")
        storage_budget = job.storage_budget
    if inline_limit is not None and (type(inline_limit) is not int or inline_limit < 0):
        raise ValueError("Invalid history byte limit.")
    platform_storage._validate_timeout(storage_timeout)
    if destination.exists() or destination.is_symlink():
        if not resume:
            raise FileExistsError(destination)
        return _confirm_restore(destination, expected_id, inline_limit, storage_timeout, catalog_limit)
    with _phase("project_restore"), _choose(path, backup, expected_id, catalog_limit) as (project, reason):
        report = project.info()
        size = report["file_bytes"] + len(project._index.head)
        with ExitStack() as stack:
            stack.enter_context(platform_storage.journal_lock(destination.parent, timeout=storage_timeout))
            if destination.exists() or destination.is_symlink():
                if not resume:
                    raise FileExistsError(destination)
                # Another restorer won. Do not nest parent and journal locks.
                stack.close()
                return _confirm_restore(destination, expected_id, inline_limit, storage_timeout, catalog_limit)
            stack.enter_context(_admit(storage_budget, destination.parent, size))
            temp = stack.enter_context(TemporaryDirectory(
                dir=destination.parent, prefix=".sc-restore-"))
            stage = Path(temp)
            _unpack(project, stage, inline_limit, storage_timeout, catalog_limit)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            _checkpoint()
            try:
                platform_storage.replace(stage, destination)
                platform_storage.sync_directory(destination.parent)
            except OSError as exc:
                raise JournalCommitUnknown(None, operation="project_restore",
                                           position=report["position"], cause=exc) from exc
        return dict(report, source="primary" if reason is None else "backup",
                    primary_error=reason, embedded=True)
