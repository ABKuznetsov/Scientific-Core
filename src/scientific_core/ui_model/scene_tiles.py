"""Private numeric clipping index installed once per trusted spawn worker."""
from struct import Struct

from ..resources import Resources


_NODE = Struct("<6d4Q")


def storage_bytes(size):
    """Reserve complete pages once, independently of the owner's reported view length."""
    from mmap import PAGESIZE
    return (size + PAGESIZE - 1) // PAGESIZE * PAGESIZE


def _encode(tile, target, offset):
    lower, upper, first, stop, children = tile
    left = right = 0
    end = offset + 1
    if children:
        left = end
        right = _encode(children[0], target, left)
        end = _encode(children[1], target, right)
    _NODE.pack_into(target, offset * _NODE.size, *lower, *upper, first, stop, left, right)
    return end


def _exact(tile):
    return (all(type(n) is float or abs(n) <= 2**53 for n in tile[0] + tile[1])
            and all(_exact(child) for child in tile[4]))


def install(tiles, shared, group, lifetime):
    """Return tile offsets, local table and initializer argument for the children."""
    # A heterogeneous scene can have integer bounds beyond exact binary64 range.
    # Preserve the original process path for these scenes.
    if not all(map(_exact, tiles)):
        if shared:
            raise ValueError("Shared clipping requires exact float bounds.")
        return tiles, None, None
    size = _NODE.size * sum(2 * (tile[3] - tile[2]) - 1 for tile in tiles)
    if shared:
        from multiprocessing.shared_memory import SharedMemory
        capacity = storage_bytes(size)
        lifetime.enter_context(group.reserve(Resources(memory_bytes=capacity)))
        segment = SharedMemory(create=True, size=capacity)
        lifetime.callback(segment.unlink)
        lifetime.callback(segment.close)
        data = segment.buf
    else:
        data = bytearray(size)
    offsets = []
    offset = 0
    for tile in tiles:
        offsets.append(offset)
        offset = _encode(tile, data, offset)
    if shared:
        # Page padding never belongs to the serialized table.
        table = data[:size].toreadonly()
        lifetime.callback(table.release)
        return tuple(offsets), table, (segment.name, size)
    data = bytes(data)
    return tuple(offsets), data, data


def _legacy_reader(name, size):
    # CPython 3.11/12 SharedMemory always registers a reader for unlink.
    # Use its POSIX primitive directly. Never unregister a shared tracker
    # entry, which could remove the owner's only crash cleanup.
    import mmap
    import os
    from _posixshmem import shm_open

    fd = shm_open("/" + name, os.O_RDONLY, 0)
    try:
        if os.fstat(fd).st_size < size:
            raise ValueError("Incomplete clipping table.")
        return memoryview(mmap.mmap(fd, size, access=mmap.ACCESS_READ))
    finally:
        os.close(fd)


def _close_reader(view, segment):
    view.release()
    segment.close()


def attach(payload):
    if not isinstance(payload, tuple):
        return payload
    import os
    import sys
    from multiprocessing.shared_memory import SharedMemory
    from multiprocessing.util import Finalize

    name, size = payload
    if type(size) is not int or size <= 0 or size % _NODE.size:
        raise ValueError("Invalid clipping table length.")
    if os.name == "posix" and sys.version_info < (3, 13):
        return _legacy_reader(name, size)
    # Only the creator tracks unlink. Windows retires the mapping on final
    # handle close and can report a page-rounded length to the reader.
    options = {"track": False} if sys.version_info >= (3, 13) else {}
    segment = SharedMemory(name=name, **options)
    try:
        if segment.size < size:
            raise ValueError("Incomplete clipping table.")
        view = segment.buf[:size].toreadonly()
    except BaseException:
        segment.close()
        raise
    Finalize(None, _close_reader, args=(view, segment), exitpriority=10)
    return view
