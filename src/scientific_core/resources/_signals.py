"""Best-effort cross-process release notices. Only the machine ledger can admit work."""
import mmap
import os
import stat
from struct import pack, unpack

from .budget import _FIELDS
from .policy import monotonic


_SIZE = 4096
_MAGIC = b"SCWake01"
# Separate CPU yield from full lease close. Collisions and counter wrap are
# harmless because a watch has a bounded lifetime and never grants capacity.
_BUCKETS = 1024


def busy(page):
    # A peer dying inside the gate must never disable recovery. Even a torn
    # or stale timestamp can at most delay a probe for one millisecond.
    try:
        if page is not None:
            stamp = unpack("=d", page[-8:])[0]
            return stamp > 0 and 0 <= monotonic() - stamp < .001
    except (OSError, ValueError):
        pass
    return False


def mark(page, held):
    try:
        if page is not None:
            page[-8:] = pack("=d", monotonic()) if held else b"\0" * 8
    except (OSError, ValueError):
        pass


def open_page(directory):
    """Called under the machine gate. Never resize or replace an existing page."""
    path = directory / "machine-wake-v1.bin"
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != _SIZE or info.st_nlink != 1:
                return None
            fd = os.open(path, flags)
            fresh = False
        else:
            fresh = True
        try:
            if fresh:
                if os.write(fd, _MAGIC.ljust(_SIZE, b"\0")) != _SIZE:
                    return None
            else:
                current = os.fstat(fd)
                if (not os.path.samestat(info, current) or current.st_size != _SIZE
                        or current.st_nlink != 1 or os.read(fd, len(_MAGIC)) != _MAGIC):
                    return None
            return mmap.mmap(fd, _SIZE, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)
    except (OSError, ValueError, OverflowError, MemoryError):
        return None


def notify(page, index, *, parked=False):
    """Release precedes the hint. No new lock, file open, durable write or callback."""
    if page is None:
        return
    offset = len(_MAGIC) + index % _BUCKETS
    try:
        if not parked:
            page[offset] = (page[offset] + 1) & 255
        offset += _BUCKETS
        page[offset] = (page[offset] + 1) & 255
    except (OSError, ValueError, IndexError):
        pass


def _exclusive_turn(waiting, turns, index, request, limits):
    """Only queue behind a predecessor if the pair cannot fit even on an idle host."""
    predecessor = None
    for other, _, _, _ in waiting:
        if other == index:
            break
        hint = turns.get(str(other))
        if not hint or not hint[3]:
            continue
        for field, (need, room) in enumerate(zip(request._values(), limits._values())):
            if need + hint[3][field] > room:
                # Cancellation or release of the nearest incompatible ticket
                # matters. CPU can also be returned while its job is waiting.
                predecessor = len(_MAGIC) + other % _BUCKETS + (0 if field else _BUCKETS)
                break
    return predecessor


def watch(before, records, reason, request, limits, blocker, *, index, waiting, turns):
    """Keep only blockers whose release can change this particular decision."""
    if waiting and (reason == "turn" or reason in _FIELDS):
        offset = _exclusive_turn(waiting, turns, index, request, limits)
        if offset is not None:
            return ((offset, before[offset]),)
    if reason == "turn":
        offset = len(_MAGIC) + blocker % _BUCKETS
        # A third party returning CPU can also allow both tickets to fit.
        offsets = {offset}
        for index, grant, _, _ in records:
            if grant:
                offsets.add(len(_MAGIC) + index % _BUCKETS + (_BUCKETS if grant[0] else 0))
        return tuple((i, before[i]) for i in offsets)
    if reason == "units":
        wanted = dict(request.units)
        offsets = {len(_MAGIC) + i % _BUCKETS for i, grant, _, _ in records
                   if grant and any(name in wanted for name, _ in grant[6])}
        return tuple((i, before[i]) for i in offsets) or None
    if reason not in _FIELDS:
        return None
    field = _FIELDS.index(reason)
    base = len(_MAGIC) + (0 if field else _BUCKETS)
    # A single large grant can make admission impossible even if all other
    # owners leave. Watch that holder only, then reconcile all grants again.
    room = getattr(limits, reason) - getattr(request, reason)
    watches = []
    for index, grant, _, _ in records:
        if grant and grant[field]:
            offset = base + index % _BUCKETS
            item = offset, before[offset]
            if grant[field] > room:
                return (item,)
            watches.append(item)
    return tuple(watches) or None


def changed(page, watches):
    try:
        for offset, stamp in watches:
            if page[offset] != stamp:
                return True
    except (OSError, ValueError, IndexError):
        return True
    return False
