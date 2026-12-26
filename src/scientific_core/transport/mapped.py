"""Private, bounded read-only windows over already sealed file handles."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import os
from threading import RLock

try:
    import mmap
except ImportError:  # Optional OS facility.
    mmap = None


@dataclass(frozen=True, slots=True)
class MappingUsage:
    limit: int
    max_maps: int
    mapped_bytes: int
    open_maps: int
    pinned_maps: int
    hits: int
    misses: int
    evictions: int
    fallbacks: int
    mapped_reads: int
    mapped_input_bytes: int


@dataclass(slots=True)
class _Region:
    mapping: object
    size: int
    grant: object = None
    pins: int = 0
    retire: bool = False


class _Windows:
    """One LRU per resolver. Never hand a file, map or view to application code."""

    def __init__(self, limit, max_maps):
        if type(limit) is not int or limit < 0 or type(max_maps) is not int or max_maps < 1:
            raise ValueError("Invalid mapping limits.")
        self.limit, self.max_maps = limit, max_maps
        self._lock = RLock()
        self._entries = OrderedDict()
        self._size = self._hits = self._misses = self._evictions = 0
        self._fallbacks = self._reads = self._bytes = 0
        self._discard = False
        self._group = None

    def bind(self, group):
        """Optional named host limits apply across readers, including child groups."""
        self._units = dict(group._host.limits.units)
        if self._units.keys() & {"mmap_bytes", "mmap_regions"}:
            self._group = group
            limits = dict(group.limits.units)
            if "mmap_bytes" in self._units:
                self.limit = min(self.limit, limits.get("mmap_bytes", 0))
            if "mmap_regions" in self._units:
                self.max_maps = min(self.max_maps, limits.get("mmap_regions", 0))

    def _charge(self, extent):
        from ..resources import Resources
        request = Resources(units=tuple((key, value) for key, value in
                                        (("mmap_bytes", extent), ("mmap_regions", 1))
                                        if key in self._units))
        self._group._host._change(self._group, request)
        return request

    def _release(self, grant):
        if grant is not None:
            from ..resources import Resources
            self._group._host._change(None, Resources(), source=self._group, previous=grant)

    def usage(self):
        with self._lock:
            return MappingUsage(self.limit, self.max_maps, self._size, len(self._entries),
                                sum(r.pins > 0 for r in self._entries.values()),
                                self._hits, self._misses, self._evictions, self._fallbacks,
                                self._reads, self._bytes)

    def _remove(self, key):
        region = self._entries[key]
        region.mapping.close()
        self._release(region.grant)
        del self._entries[key]
        self._size -= region.size
        self._evictions += 1

    def trim(self, *, discard=False):
        with self._lock:
            self._discard |= discard
            for key, region in tuple(self._entries.items()):
                if not region.pins:
                    self._remove(key)
                else:
                    region.retire = True

    def _pin(self, reader, offset, size):
        if mmap is None or size > self.limit:
            return None
        granule = mmap.ALLOCATIONGRANULARITY
        base = offset - offset % granule
        extent = offset - base + size
        if extent > self.limit:
            return None
        # A small enough file needs just one mapping. The limit covers virtual
        # addresses, independent of the bytes actually paged in by the OS.
        key = reader, base, extent
        if reader in self._entries:
            key, base = reader, 0
        region = self._entries.get(key)
        if region is not None:
            self._entries.move_to_end(key)
            self._hits += 1
        else:
            self._misses += 1
            length = os.fstat(reader.fileno()).st_size
            if base + extent > length:
                raise ValueError("Sealed file is shorter than its manifest.")
            if length <= self.limit:
                key, base, extent = reader, 0, length
            while self._size + extent > self.limit or len(self._entries) >= self.max_maps:
                victim = next((k for k, r in self._entries.items() if not r.pins), None)
                if victim is None:
                    return None
                self._remove(victim)
            grant = None
            if self._group is not None:
                from ..resources import ResourceBusy
                try:
                    grant = self._charge(extent)
                except ResourceBusy:
                    return None
            try:
                mapping = mmap.mmap(reader.fileno(), extent, access=mmap.ACCESS_READ, offset=base)
                region = self._entries[key] = _Region(mapping, extent, grant)
            except BaseException as exc:
                self._release(grant)
                if isinstance(exc, (OSError, OverflowError, MemoryError, ValueError)):
                    return None
                raise
            self._size += extent
        region.pins += 1
        self._reads += 1
        self._bytes += size
        return key, region, offset - base

    @contextmanager
    def acquire(self, reader, offset, size, *, transient=False):
        with self._lock:
            pinned = self._pin(reader, offset, size)
            if pinned is None:
                self._fallbacks += 1
        if pinned is None:
            yield None
            return
        key, region, start = pinned
        try:
            with memoryview(region.mapping) as owner, owner[start:start + size] as data:
                yield data
        finally:
            with self._lock:
                region.pins -= 1
                if transient:
                    region.retire = True
                if not region.pins and (region.retire or self._discard):
                    self._remove(key)


class _Export:
    """Only multiprocessing spawn may transfer the pinned read-only handle."""

    def __init__(self, reader, manifest, proof):
        self._reader = reader
        self._manifest = manifest
        self._proof = proof

    def __reduce__(self):
        from multiprocessing.context import get_spawning_popen
        popen = get_spawning_popen()
        if popen is None or self._reader is None:
            raise TypeError("Pass the live handoff to a trusted spawned process.")
        fd = self._reader.fileno()
        if os.name == "nt":
            import msvcrt
            handle = popen.duplicate_for_child(msvcrt.get_osfhandle(fd))
        else:
            from multiprocessing.reduction import DupFd
            handle = DupFd(fd)
        return _Received, (handle, self._manifest, self._proof)


class _Received:
    """One local attachment. Disk space remains charged to the exporting owner."""

    def __init__(self, handle, manifest, proof):
        if os.name == "nt":
            from ..platform_storage._windows import _stream
            self._reader = _stream(handle, False)
        else:
            self._reader = os.fdopen(handle.detach(), "rb", buffering=0)
        self._manifest, self._proof = manifest, proof

    @contextmanager
    def open(self, group, *, mmap_bytes, max_maps=16):
        from contextlib import ExitStack
        from ..resources import Resources
        reader, self._reader = self._reader, None
        if reader is None:
            raise RuntimeError("Shared generation already consumed.")
        with ExitStack() as held:
            held.enter_context(reader)
            held.enter_context(group.reserve(Resources(files=1)))
            manifest = self._manifest
            position, locations = 0, {}
            for block in manifest.blocks:
                locations[block.stored] = reader, position
                position += block.stored.size
            if (manifest._digest() != self._proof
                    or os.fstat(reader.fileno()).st_size != position):
                raise ValueError("Invalid shared generation.")
            if os.name == "nt" and not mmap_bytes:
                raise ValueError("Shared Windows readers require mapped windows.")
            ref = manifest.logical
            resolver = group.disk_resolver(
                mmap_bytes=mmap_bytes, max_maps=max_maps, max_blocks=len(manifest.blocks),
                max_block=max((b.logical.size for b in manifest.blocks), default=1),
                max_total=ref.size)
            try:
                store = resolver._store
                with store._lock:
                    store._require_open()
                    store.mapping_required = os.name == "nt"
                    store.files.enter_context(held.pop_all())
                    store.chunks.update(locations)
                    store.readers[ref] = reader
                    resolver._verified[ref] = manifest, self._proof
                    resolver._manifests[ref] = manifest
                yield resolver
            finally:
                resolver.close()
