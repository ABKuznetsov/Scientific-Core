"""Experimental ordered byte blocks with verified logical and physical identities."""
from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from threading import Lock
import json
import zlib

from ..identity import ContentFingerprint
from ..lifecycle import ScopeClosed
from .. import platform_storage
from ..runtime.context import _active
from ..runtime.diagnostics import _counters
from . import DataRef, FileResolver
from .disk import TemporaryDiskBudget, _verified_stream
from .memory import MemoryBudget, _hold_payload, _read_workspace
from .cache import CacheMetrics, CacheMiss, CachePolicy
from .mapped import _Export, _Windows


def _ref(digest, size):
    return DataRef(ContentFingerprint("raw-bytes-v1", digest), size)


def _checkpoint():
    context = _active.get()
    if context is not None:
        context.checkpoint()


def _inflate(physical, size):
    decoder = zlib.decompressobj()
    try:
        data = decoder.decompress(physical, size + 1)
    except zlib.error as error:
        raise ValueError("Invalid compressed block.") from error
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("Incomplete, oversized or trailing compressed data.")
    return data


@dataclass(frozen=True, slots=True)
class ChunkRef:
    logical: DataRef
    stored: DataRef
    codec: str

    def __post_init__(self):
        if type(self.logical) is not DataRef or type(self.stored) is not DataRef:
            raise TypeError("Expected logical and physical DataRef.")
        if type(self.codec) is not str or self.codec not in ("raw", "zlib") or min(self.logical.size, self.stored.size) <= 0:
            raise ValueError("Invalid codec or empty block.")
        if self.codec == "raw" and self.logical != self.stored:
            raise ValueError("Raw references must match.")

    @property
    def read_buffer_bytes(self):
        """Transient payload reservation for a cache miss, including sentinel bytes."""
        size = self.stored.size + 1
        if self.codec == "zlib":
            size += self.logical.size + 1
        return size


@dataclass(frozen=True, slots=True)
class ChunkManifest:
    logical: DataRef
    blocks: tuple[ChunkRef, ...]

    def __post_init__(self):
        if type(self.logical) is not DataRef or type(self.blocks) is not tuple or any(
                type(b) is not ChunkRef for b in self.blocks):
            raise TypeError("Expected a DataRef and an ordered tuple of blocks.")
        if sum(b.logical.size for b in self.blocks) != self.logical.size:
            raise ValueError("Block sizes disagree with object length.")

    def _parts(self):
        # Stream the canonical v1 encoding, without building a second block table.
        def pair(ref):
            return f'["{ref.fingerprint.sha256}",{ref.size}]'
        yield f'[1,{pair(self.logical)},['.encode()
        for i, block in enumerate(self.blocks):
            prefix = "," if i else ""
            yield f'{prefix}["{block.codec}",{pair(block.logical)},{pair(block.stored)}]'.encode()
        yield b"]]"

    def encode(self):
        return b"".join(self._parts())

    def _digest(self):
        digest = sha256()
        for i, part in enumerate(self._parts()):
            if i % 1024 == 0:
                _checkpoint()
            digest.update(part)
        return digest.hexdigest()

    @classmethod
    def decode(cls, payload, *, max_bytes=8 * 1024 * 1024):
        if type(payload) is not bytes or len(payload) > max_bytes:
            raise ValueError("Manifest exceeds input budget.")
        version, logical, blocks = json.loads(payload)
        if type(version) is not int or version != 1 or type(blocks) is not list:
            raise ValueError("Unsupported chunk manifest.")
        return cls(_ref(*logical), tuple(ChunkRef(_ref(*raw), _ref(*stored), codec)
                                         for codec, raw, stored in blocks))


class ChunkStore:
    """One trusted host owns storage, manifests and the optional verified-byte cache."""

    def __init__(self, directory, *, max_block=1024 * 1024, max_total=1024**3,
                 max_blocks=65536, cache_bytes=0, memory_budget=None, storage_budget=None):
        if storage_budget is not None:
            from ..resources import PersistentStorageBudget
            if type(storage_budget) is not PersistentStorageBudget:
                raise TypeError("Expected a persistent storage budget.")
        self._storage_budget = storage_budget
        self._configure(max_block, max_total, max_blocks, cache_bytes, memory_budget)
        self.storage = FileResolver(directory)

    def _configure(self, max_block, max_total, max_blocks, cache_bytes, memory_budget):
        self._retired = False
        for limit in (max_block, max_total, max_blocks, cache_bytes):
            if type(limit) is not int or limit < 0:
                raise ValueError("Expected nonnegative integer budgets.")
        if not max_block:
            raise ValueError("Expected a positive block budget.")
        self.max_block = max_block
        self.max_total = max_total
        self.max_blocks = max_blocks
        self.cache_bytes = cache_bytes
        self._cache = OrderedDict()
        self._cached_size = 0
        if memory_budget is not None and not isinstance(memory_budget, MemoryBudget):
            raise TypeError("Expected MemoryBudget.")
        self._budget = memory_budget
        self._lock = Lock() if memory_budget is None else memory_budget._lock
        self._hits = self._misses = self._bypasses = self._evictions = 0
        if memory_budget is not None:
            memory_budget._attach(self)

    def write(self, blocks, *, codec="raw"):
        """Consume nonempty immutable byte blocks once. Publish the manifest on success."""
        self._check_lifetime()
        return self._encode(blocks, codec, self._put_block)

    def _check_lifetime(self):
        if self._retired:
            raise ScopeClosed("Temporary block assembly has ended.")

    @contextmanager
    def assembly(self):
        """Isolate scratch files and blocks for one writer until context exit."""
        if type(self) is not ChunkStore:
            raise TypeError("Assembly requires a writable file-backed ChunkStore.")
        self._check_lifetime()
        directory = self.storage.directory.resolve(strict=True)
        budget = self._storage_budget
        if budget is not None:
            budget._check_root(directory)
        # Serialize directory changes with persistent-budget tree scans. Do
        # not hold a lock while the caller computes or verifies an archive.
        guard = budget._lock if budget is not None else nullcontext()
        with guard:
            temp = TemporaryDirectory(dir=directory, prefix=".assembly-")
        try:
            root = Path(temp.name)
            scratch = ChunkStore(root / "blocks", max_block=self.max_block, max_blocks=self.max_blocks,
                                 max_total=self.max_total, memory_budget=self._budget, storage_budget=budget)
            try:
                yield ChunkAssembly(self, root, scratch)
            finally:
                scratch._retired = True
                scratch.clear_cache()
        finally:
            with guard:
                temp.cleanup()

    def _put_block(self, payload, expected):
        from ..resources.storage import _admit
        directory = self.storage.directory
        path = directory / expected.fingerprint.sha256
        try:
            metadata = path.lstat()
            if S_ISREG(metadata.st_mode) and metadata.st_size == expected.size:
                # File names alone never establish integrity. Compare in bounded
                # runs against the exact bytes that produced the address.
                count = min(expected.size, 65536)
                with _hold_payload(self._budget, count), path.open("rb", buffering=0) as stream, \
                        memoryview(payload) as data:
                    for start in range(0, expected.size, count):
                        _checkpoint()
                        if stream.read(count) != data[start:start+count]:
                            break
                    else:
                        if not stream.read(1):
                            return expected, False
        except FileNotFoundError:
            pass
        with _admit(self._storage_budget, directory, expected.size):
            return self.storage.put(BytesIO(payload), expected), True

    def _compress(self, data):
        return zlib.compress(data)

    def _encode(self, blocks, codec, put):
        if type(codec) is not str or codec not in ("raw", "zlib"):
            raise ValueError("Unsupported lossless codec.")
        digest = sha256()
        total = 0
        entries = []
        for data in blocks:
            _checkpoint()
            if type(data) is not bytes or not 0 < len(data) <= self.max_block:
                raise ValueError("Invalid logical block.")
            total += len(data)
            if total > self.max_total or len(entries) >= self.max_blocks:
                raise ValueError("Object exceeds configured budget.")
            logical = _ref(sha256(data).hexdigest(), len(data))
            physical = self._compress(data) if codec == "zlib" else data
            expected = logical if codec == "raw" else _ref(sha256(physical).hexdigest(), len(physical))
            stored, written = put(physical, expected)
            entries.append(ChunkRef(logical, stored, codec))
            digest.update(data)
            metrics = _counters()
            if metrics is not None and written:
                metrics.written_blocks += 1
                metrics.written_bytes += stored.size
            elif metrics is not None:
                metrics.reused_blocks += 1
            del physical, data
        _checkpoint()
        return ChunkManifest(_ref(digest.hexdigest(), total), tuple(entries))

    def _validate(self, manifest):
        self._check_lifetime()
        if type(manifest) is not ChunkManifest or manifest.logical.size > self.max_total or len(manifest.blocks) > self.max_blocks:
            raise ValueError("Manifest exceeds configured budget.")

    def cache_metrics(self):
        with self._lock:
            return CacheMetrics(self._hits, self._misses, self._bypasses, self._evictions, self._cached_size)

    def clear_cache(self):
        with self._lock:
            self._cache.clear()
            self._cached_size = 0

    def _validate_block(self, block):
        # Bound both buffers before opening or inflating any physical object.
        if block.logical.size > self.max_block or block.stored.size > self.max_block + self.max_block // 100 + 64:
            raise ValueError("Block exceeds configured budget.")

    def read_block(self, manifest, index, *, policy=CachePolicy.REUSE):
        if type(policy) is not CachePolicy:
            raise TypeError("Expected CachePolicy.")
        self._validate(manifest)
        if type(index) is not int or not 0 <= index < len(manifest.blocks):
            raise IndexError("Block index outside manifest.")
        block = manifest.blocks[index]
        self._validate_block(block)
        with self._lock:
            if policy is CachePolicy.BYPASS:
                self._bypasses += 1
            elif block in self._cache:
                self._hits += 1
                if (metrics := _counters()) is not None:
                    metrics.cache_hits += 1
                if policy is not CachePolicy.SEQUENTIAL:
                    self._cache.move_to_end(block)
                return self._cache[block]
            else:
                self._misses += 1
                if (metrics := _counters()) is not None:
                    metrics.cache_misses += 1
                if policy is CachePolicy.CACHE_ONLY:
                    raise CacheMiss(block.logical)
        with ExitStack() as reservations:
            if self._budget is not None:
                reservations.enter_context(self._budget.reserve(block.read_buffer_bytes))
            data = self._decode_block(block)
            metrics = _counters()
            if metrics is not None:
                metrics.blocks += 1
                metrics.stored_bytes += block.stored.size
                metrics.decoded_bytes += len(data)
            with self._lock:
                # Task-owned read buffers return to the task. Cache admission
                # may only use capacity left outside every live reservation.
                reservations.close()
                if policy is CachePolicy.REUSE and len(data) <= self.cache_bytes and block not in self._cache:
                    capacity = self.cache_bytes if self._budget is None else self._budget._cache_capacity(self)
                    if len(data) > capacity:
                        return data
                    while self._cached_size + len(data) > capacity:
                        self._evict_oldest()
                    self._cache[block] = data
                    self._cached_size += len(data)
        return data

    def _borrow(self, manifest, index, policy):
        return nullcontext(self.read_block(manifest, index, policy=policy))

    def _evict_oldest(self):
        # Caller holds the cache lock (shared by all stores under one budget).
        _, old = self._cache.popitem(last=False)
        self._cached_size -= len(old)
        self._evictions += 1
        return len(old)

    def _physical(self, block):
        with (self.storage.directory / block.stored.fingerprint.sha256).open("rb") as stream:
            return stream.read(block.stored.size + 1)

    def _checked_physical(self, block):
        physical = self._physical(block)
        if len(physical) != block.stored.size or sha256(physical).hexdigest() != block.stored.fingerprint.sha256:
            raise ValueError("Corrupt physical block.")
        return physical

    def _decode_block(self, block):
        physical = self._checked_physical(block)
        if block.codec == "raw":
            return physical  # ChunkRef enforces equal logical and physical identities.
        data = _inflate(physical, block.logical.size)
        if len(data) != block.logical.size or sha256(data).hexdigest() != block.logical.fingerprint.sha256:
            raise ValueError("Corrupt logical block.")
        return data

    def iter_blocks(self, manifest, *, policy=CachePolicy.SEQUENTIAL):
        """Check each block before yield and the whole digest at exhaustion."""
        self._validate(manifest)
        digest = sha256()
        for index in range(len(manifest.blocks)):
            _checkpoint()
            data = self.read_block(manifest, index, policy=policy)
            digest.update(data)
            yield data
            del data
        _checkpoint()
        if digest.hexdigest() != manifest.logical.fingerprint.sha256:
            raise ValueError("Logical object digest mismatch.")


@dataclass(frozen=True, slots=True, eq=False)
class ChunkAssembly:
    """Borrowed staging area. Only a verified final manifest can leave it."""
    _destination: ChunkStore
    directory: Path
    store: ChunkStore

    def publish(self, manifest):
        """Consume this stage and return the manifest usable in the destination."""
        source, target = self.store, self._destination
        source._validate(manifest)
        target._validate(manifest)
        if (self.directory.parent != target.storage.directory.resolve(strict=True)
                or source.storage.directory != self.directory / "blocks"):
            raise ValueError("Invalid assembly directory.")
        # Validate before the first move, even for blocks already present in
        # the destination. A name match alone never authorizes reuse.
        moves = {}
        peak = 0
        for block in manifest.blocks:
            _checkpoint()
            source._validate_block(block)
            peak = max(peak, block.read_buffer_bytes)
            name = block.stored.fingerprint.sha256
            if name in moves:
                continue
            path = source.storage.directory / name
            if not S_ISREG(path.lstat().st_mode):
                raise ValueError("Invalid temporary block.")
            existing = self.directory.parent / name
            try:
                info = existing.lstat()
            except FileNotFoundError:
                moves[name] = True
            else:
                if not S_ISREG(info.st_mode):
                    raise ValueError("Invalid destination block.")
                with _hold_payload(target._budget, block.stored.size + 1):
                    target._checked_physical(block)
                moves[name] = False
        with _read_workspace(source._budget, peak, peak):
            for payload in source.iter_blocks(manifest, policy=CachePolicy.BYPASS):
                del payload
        # Both directories are on the same volume. Moving a block adds no
        # payload bytes to the storage budget. Never sweep the parent store.
        budget = target._storage_budget
        source._retired = True
        for name, needed in moves.items():
            if not needed:
                continue
            _checkpoint()
            with budget._lock if budget is not None else nullcontext():
                platform_storage.replace(source.storage.directory / name, self.directory.parent / name)
        return manifest


class ChunkResolver:
    """Expose host-selected logical objects to consumers of the verified read profile."""

    def __init__(self, store, manifests, *, disk_budget=None, recheck_stored=False):
        if type(recheck_stored) is not bool:
            raise TypeError("Expected a boolean stored-byte policy.")
        self._recheck_stored = recheck_stored
        if disk_budget is not None and not isinstance(disk_budget, TemporaryDiskBudget):
            raise TypeError("Expected TemporaryDiskBudget.")
        self._disk_budget = disk_budget
        self._store = store
        self._manifests = {}
        self._verified = {}
        for manifest in manifests:
            store._validate(manifest)
            if manifest.logical in self._manifests:
                raise ValueError("Select one representation per logical object.")
            self._manifests[manifest.logical] = manifest

    def _manifest(self, ref):
        metrics = _counters()
        if metrics is not None:
            metrics.manifests += 1
        if type(ref) is not DataRef:
            raise TypeError("Expected DataRef.")
        try:
            return self._manifests[ref]
        except KeyError as error:
            if any(r.fingerprint == ref.fingerprint for r in self._manifests):
                raise ValueError("Incorrect logical object size.") from error
            raise FileNotFoundError("Logical object unavailable.") from error

    def verify(self, ref):
        manifest = self._manifest(ref)
        for block in self._store.iter_blocks(manifest, policy=CachePolicy.BYPASS):
            del block
        # This binds the immutable order to the logical digest. It does not
        # certify that any file still has those bytes on a later read.
        if ref not in self._verified:
            self._verified[ref] = (manifest, manifest._digest())

    def array(self, descriptor, *, max_output_bytes=64 * 1024**2):
        """Create a host-owned view over the exact selected representation."""
        from ..data import ChunkedArray
        manifest = self._manifest(descriptor.content)
        array = ChunkedArray(self._store, manifest, descriptor, max_output_bytes=max_output_bytes)
        proof = self._verified.get(descriptor.content)
        if proof is not None and proof[0] is manifest:
            # Evidence for the immutable block order only. Never a cache of live file integrity.
            array._verified_manifest = manifest
        return array

    def _binding(self, ref, array):
        manifest = self._manifest(ref)
        proof = self._verified.get(ref)
        if (array._store is not self._store or array._manifest is not manifest
                or proof is None or proof[0] is not manifest):
            raise ValueError("Array requires the verified manifest of this resolver.")
        return proof[1]

    def _recheck(self, ref):
        # A previous complete scan proves this exact encoding decodes to ref.
        # All physical data must still be read from storage and match byte for byte.
        manifest = self._manifest(ref)
        proof = self._verified.get(ref)
        if proof is None or proof[0] is not manifest:
            return self.verify(ref)
        store = self._store
        store._validate(manifest)
        metrics = _counters()
        for block in manifest.blocks:
            _checkpoint()
            store._validate_block(block)
            with _hold_payload(store._budget, block.stored.size + 1):
                store._checked_physical(block)
            if metrics is not None:
                metrics.blocks += 1
                metrics.stored_bytes += block.stored.size
        _checkpoint()

    def _copy_manifest(self, manifest, write):
        # Keep one reusable allowance through both decoding and the file write.
        budget = self._store._budget
        peak = max((b.read_buffer_bytes for b in manifest.blocks), default=0)
        with _read_workspace(budget, peak, peak):
            for block in self._store.iter_blocks(manifest, policy=CachePolicy.BYPASS):
                write(block)
                del block

    @contextmanager
    def open(self, ref):
        manifest = self._manifest(ref)
        with _verified_stream(ref.size, self._disk_budget, lambda write: self._copy_manifest(manifest, write)) as verified:
            yield verified


class _SealedStore(ChunkStore):
    """Private append-only physical representation. Only immutable bytes enter it."""

    def __init__(self, budget, max_block, max_total, max_blocks):
        self._configure(max_block, max_total, max_blocks, 0, budget)
        self.chunks = {}
        self.closed = False
        self.resident = 0

    def _require_open(self):
        if self.closed:
            raise ScopeClosed("Sealed storage generation is closed.")

    def _validate(self, manifest):
        self._require_open()
        super()._validate(manifest)

    def _physical(self, block):
        with self._lock:
            self._require_open()
            return self.chunks[block.stored]

    def _compress(self, data):
        size = len(data)
        limit = size + size // 100 + 64
        with _hold_payload(self._budget, limit + size + 1):
            payload = zlib.compress(data)
            if type(payload) is not bytes or len(payload) > limit or _inflate(payload, size) != data:
                raise ValueError("Compressed block failed verification during write.")
            return payload


class SealedChunkResolver(ChunkResolver):
    """Host-owned, bounded in-memory generation. Own it with a ResourceScope."""

    def __init__(self, memory_budget, *, max_block=1024**2, max_total=1024**3,
                 max_blocks=65536, disk_budget=None):
        if not isinstance(memory_budget, MemoryBudget):
            raise TypeError("Sealed storage requires a MemoryBudget.")
        super().__init__(_SealedStore(memory_budget, max_block, max_total, max_blocks), (),
                         disk_budget=disk_budget)

    def _manifest(self, ref):
        with self._store._lock:
            self._store._require_open()
            return super()._manifest(ref)

    def write(self, blocks, *, codec="raw", expected=None):
        """Seal a complete stream. Repeated content keeps its original representation."""
        if expected is not None and type(expected) is not DataRef:
            raise TypeError("Expected a DataRef.")
        store = self._store
        store._require_open()
        staged = {}
        charged = 0

        def put(data, ref):
            nonlocal charged
            with store._lock:
                store._require_open()
                if ref not in staged and ref not in store.chunks:
                    # Persistent bytes must outlive the task's transient allowance.
                    if not store._budget._try_acquire(ref.size):
                        raise MemoryError("Sealed blocks exceed the shared memory budget.")
                    charged += ref.size
                    staged[ref] = data
                    return ref, True
            return ref, False

        try:
            manifest = store._encode(blocks, codec, put)
            ref = manifest.logical
            if expected is not None and ref != expected:
                raise ValueError("Written bytes do not match the expected identity.")
            proof = (manifest, manifest._digest())
            _checkpoint()
            with store._lock:
                store._require_open()
                if ref in self._manifests:
                    return self._manifests[ref]
                # Other completed writes can only add the same immutable bytes.
                fresh = {key: data for key, data in staged.items() if key not in store.chunks}
                retained = sum(key.size for key in fresh)
                try:
                    store.chunks.update(fresh)
                    self._verified[ref] = proof
                    self._manifests[ref] = manifest
                except BaseException:
                    self._manifests.pop(ref, None)
                    self._verified.pop(ref, None)
                    for key in fresh:
                        store.chunks.pop(key, None)
                    raise
                store.resident += retained
                charged -= retained
                return manifest
        finally:
            store._budget._release(charged)

    def close(self):
        """Invalidate all views and release this generation's resident bytes."""
        store = self._store
        with store._lock:
            store.closed = True
            self._verified.clear()
            self._manifests.clear()
            store.chunks.clear()
            store._budget._release(store.resident)
            store.resident = 0


class _DiskGeneration(_SealedStore):
    def __init__(self, budget, max_block, max_total, max_blocks, mmap_bytes, max_maps):
        super().__init__(budget, max_block, max_total, max_blocks)
        self.files = ExitStack()
        self.windows = _Windows(mmap_bytes, max_maps)
        self.mapping_required = False
        self.group = None
        self._read_lock = Lock()
        self._users = 0
        self.readers = {}

    @contextmanager
    def _pin(self, key, *, whole=False):
        with self._lock:
            self._require_open()
            source = self.readers[key] if whole else self.chunks[key]
            self._users += 1
        try:
            yield source
        finally:
            with self._lock:
                self._users -= 1
                retire = self.closed and not self._users
            if retire:
                self.files.close()

    def _physical(self, block):
        with self._pin(block.stored) as (reader, offset), self._read_lock:
            if self.mapping_required:
                # Windows duplicate handles share a cursor. Never seek in a child.
                with self.windows.acquire(reader, offset, block.stored.size, transient=True) as data:
                    if data is None:
                        raise OSError("Shared generation cannot map this block.")
                    return bytes(data)
            return platform_storage.read_at(reader, block.stored.size, offset)

    def _borrow(self, manifest, index, policy):
        if not self.windows.limit or policy is CachePolicy.CACHE_ONLY:
            return super()._borrow(manifest, index, policy)
        self._validate(manifest)
        block = manifest.blocks[index]
        self._validate_block(block)
        return self._mapped(block, policy)

    @contextmanager
    def _mapped(self, block, policy):
        with self._lock:
            if policy is CachePolicy.BYPASS:
                self._bypasses += 1
            else:
                self._misses += 1
        size = block.stored.size
        transient = self.group is not None and self.group.pressure == "memory"
        with (_hold_payload(self._budget, block.read_buffer_bytes),
              self._pin(block.stored) as (reader, offset),
              self.windows.acquire(reader, offset, size, transient=transient) as physical):
            if physical is None:
                if self.mapping_required:
                    raise OSError("Shared generation cannot map this block.")
                with self._read_lock:
                    physical = platform_storage.read_at(reader, size, offset)
            if len(physical) != size or sha256(physical).hexdigest() != block.stored.fingerprint.sha256:
                raise ValueError("Corrupt physical block.")
            if block.codec == "raw":
                data = physical
            else:
                data = _inflate(physical, block.logical.size)
                if sha256(data).hexdigest() != block.logical.fingerprint.sha256:
                    raise ValueError("Corrupt logical block.")
            _checkpoint()
            self._require_open()
            metrics = _counters()
            if metrics is not None:
                metrics.blocks += 1
                metrics.stored_bytes += size
                metrics.decoded_bytes += len(data)
                if policy is not CachePolicy.BYPASS:
                    metrics.cache_misses += 1
                if isinstance(physical, memoryview):
                    metrics.mapped_blocks += 1
                    metrics.mapped_bytes += size
            yield data


class SealedDiskResolver(ChunkResolver):
    """Verified private copies with only read-only descriptors after publication."""

    def __init__(self, disk_budget, *, memory_budget=None, max_block=1024**2, max_total=1024**3,
                 max_blocks=65536, mmap_bytes=0, max_maps=16):
        if not platform_storage.capabilities().sealed_files:
            raise NotImplementedError("Sealed disk generations unavailable.")
        if not isinstance(disk_budget, TemporaryDiskBudget):
            raise TypeError("Expected a temporary disk budget.")
        super().__init__(_DiskGeneration(memory_budget, max_block, max_total, max_blocks,
                                          mmap_bytes, max_maps), (),
                         disk_budget=disk_budget)

    def mapping_usage(self):
        """Mapped address ranges, pin count and cumulative I/O, distinct from resident RAM."""
        return self._store.windows.usage()

    def trim_mappings(self):
        """Drop unused mappings. Active readers retain their view until the copy completes."""
        self._store.windows.trim()

    @contextmanager
    def _raw_column(self, ref):
        """Admit one immutable contiguous representation to a pinned numeric view."""
        store = self._store
        manifest = self._manifest(ref)
        if not ref.size or any(block.codec != "raw" for block in manifest.blocks):
            raise ValueError("A mapped column needs a nonempty raw representation.")
        if store.group is not None and store.group.pressure == "memory":
            raise BufferError("Defer a new pinned column under memory pressure.")
        with (store._pin(ref, whole=True) as reader,
              store.windows.acquire(reader, 0, ref.size) as data):
            if data is None:
                raise BufferError("Cannot pin the entire column within the mapping limits.")
            # Validate the actual mapping in order once per lease. A live lease
            # never changes representation, even if the host trims idle maps.
            digest = sha256()
            for offset in range(0, ref.size, 1024**2):
                _checkpoint()
                with data[offset:offset+1024**2] as part:
                    digest.update(part)
            if digest.hexdigest() != ref.fingerprint.sha256:
                raise ValueError("Mapped column digest mismatch.")
            store._require_open()
            _checkpoint()
            yield data

    @contextmanager
    def share(self, ref):
        """Pin one verified file while trusted spawned readers start, read and join."""
        with self._store._lock:
            manifest = self._manifest(ref)
            proof = self._verified[ref][1]
        with self._store._pin(ref, whole=True) as reader:
            handoff = _Export(reader, manifest, proof)
            try:
                yield handoff
            finally:
                handoff._reader = None

    def _manifest(self, ref):
        self._store._require_open()
        return super()._manifest(ref)

    def seal(self, source, manifest):
        """One host writer. Retain the checked stored representation until close()."""
        store = self._store
        store._validate(manifest)
        source._validate(manifest)
        ref = manifest.logical
        if ref in self._manifests:
            return self._manifests[ref]
        size = sum(b.stored.size for b in manifest.blocks)
        pending = {}
        with ExitStack() as held:
            if store.group is None:
                held.enter_context(self._disk_budget._reserve(size))
            else:
                from ..resources import Resources
                held.enter_context(store.group.reserve(Resources(disk_bytes=size, files=1)))
            with platform_storage.private_copy(self._disk_budget.directory, held) as (output, reader):
                for block in manifest.blocks:
                    _checkpoint()
                    store._validate_block(block)
                    source._validate_block(block)
                    with _hold_payload(store._budget, block.stored.size + 1):
                        data = source._checked_physical(block)
                        pending[block.stored] = reader, output.tell()
                        if output.write(data) != len(data):
                            raise OSError("Short disk generation write.")
                        del data
                platform_storage.sync_file(output)
            # The name and writable handle are gone. Verify the actual read-only copy.
            digest = sha256()
            for block in manifest.blocks:
                _checkpoint()
                with _hold_payload(store._budget, block.read_buffer_bytes):
                    offset = pending[block.stored][1]
                    physical = platform_storage.read_at(reader, block.stored.size, offset)
                    if len(physical) != block.stored.size or sha256(physical).hexdigest() != block.stored.fingerprint.sha256:
                        raise ValueError("Corrupt disk generation.")
                    data = _inflate(physical, block.logical.size) if block.codec == "zlib" else physical
                    if len(data) != block.logical.size or sha256(data).hexdigest() != block.logical.fingerprint.sha256:
                        raise ValueError("Corrupt logical block.")
                    digest.update(data)
                    del physical, data
            if digest.hexdigest() != ref.fingerprint.sha256:
                raise ValueError("Logical object digest mismatch.")
            proof = manifest, manifest._digest()
            _checkpoint()
            with store._lock:
                store._require_open()
                store.files.enter_context(held.pop_all())
                store.chunks.update(pending)
                store.readers[ref] = reader
                self._verified[ref] = proof
                self._manifests[ref] = manifest
        return manifest

    def close(self):
        store = self._store
        with store._lock:
            if store.closed:
                return
            store.closed = True
            self._verified.clear()
            self._manifests.clear()
            store.chunks.clear()
            store.readers.clear()
            retire = not store._users
        store.windows.trim(discard=True)
        if retire:
            store.files.close()


def _verify_live(resolver, ref):
    """Only this concrete owner can attest immutable bytes. Restore always calls verify."""
    from ..data.virtual import ArrayCatalog
    # The built-in catalog only dispatches by exact logical identity. Custom
    # catalogs and providers retain their own verify() policy.
    if type(resolver) is ArrayCatalog:
        resolver = resolver._resolve(ref)
    if type(resolver) is ChunkResolver and resolver._recheck_stored:
        return resolver._recheck(ref)
    if type(resolver) in (SealedChunkResolver, SealedDiskResolver):
        with resolver._store._lock:
            manifest = resolver._manifest(ref)
            if resolver._verified[ref][0] is not manifest:
                raise ValueError("Mismatched sealed generation.")
            metrics = _counters()
            if metrics is not None:
                metrics.proofs += 1
        return
    resolver.verify(ref)
