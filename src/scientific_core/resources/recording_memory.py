"""Short-lived source protection and host-local transfers of unused packet slots."""
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from math import ceil


_HORIZON = .25
_MIN_DELAY = .05
_COOLDOWN = .5


class _SourceMinimum:
    """Learn a bounded reserve from actual queueing, without sampling devices."""
    def __init__(self):
        self.target = self.peak = 1
        self.until = None

    def reset(self):
        self.target = 1
        self.until = None

    def decay(self, now, depth):
        if self.until is not None and now >= self.until:
            steps = 1 + int((now - self.until) / _COOLDOWN)
            self.target = max(1, self.target >> min(steps, 16))
            self.until = self.until + _COOLDOWN * steps if self.target > 1 else None
        # A rate change can precede the next cooldown. Bound protection by
        # the latest interarrival gap, including an interval still in progress.
        if self.target > 1 and depth.arrivals:
            gap = now - depth.arrivals[-1]
            if len(depth.arrivals) > 1:
                gap = max(gap, depth.arrivals[-1] - depth.arrivals[-2])
            if gap >= _MIN_DELAY:
                self.target = min(self.target, ceil(_HORIZON / gap))
        depth.floor = min(depth.floor, self.target)

    def observe(self, now, depth, occupied, capacity):
        # A burst delivered at once is not evidence of a sustained arrival rate.
        delay = now - depth.started if depth.started is not None else 0.
        self.decay(now, depth)
        if delay >= _MIN_DELAY and occupied >= 2 and depth.rate > 0:
            # Protect at most a quarter second of arrivals plus one packet.
            samples = min(occupied, depth.rate * min(_HORIZON, delay))
            target = min(depth.ceiling, 1 + ceil(samples))
            if target >= self.target:
                self.target = target
                self.until = now + _COOLDOWN
        depth.floor = min(capacity, self.target)
        self.peak = max(self.peak, depth.floor)


class _SourcePool:
    """Automatic queues of one ResourceHost. All entry points hold its memory lock."""
    def __init__(self):
        self.members = deque()
        self.reclaimed = 0

    def potential(self, host, path):
        """Read-only estimate for a variable-size job. Admission must check again."""
        room = {n: n.limits.memory_bytes - n._used.memory_bytes - n._retained for n in path}
        total = host._capacity(())
        for donor in self.members:
            if not donor.changed.acquire(blocking=False):
                continue
            try:
                amount = donor.spare_slots() * donor.slot
            finally:
                donor.changed.release()
            total += amount
            for node in donor.run._group._path:
                if node in room:
                    room[node] += amount
        return min(total, min(room.values(), default=total))

    def reclaim(self, host, path, size, purpose):
        """Only surplus above the current protected floors, after disposable caches."""
        short = {n: size + n._used.memory_bytes + n._retained - n.limits.memory_bytes for n in path}
        return self._fund(size - host._capacity(path), short, purpose=purpose)

    def borrow(self, source, now, free):
        """Fund one imminent capture, never speculative growth. The caller owns both locks."""
        if len(self.members) < 2:
            return False
        group = source.run._group
        host = group._host
        size = source.depth.slot
        needed = size - max(0, free - source.depth.margin)
        # A donor outside a tight application quota cannot free bytes inside it.
        short = {node: size - host._free_bytes(node) for node in group._path}
        if short[group] > 0:
            return False
        with self._fund(needed, short, source=source, now=now) as funded:
            if not funded:
                return False
            lease = source.depth.lease
            request = lease.request
            lease.resize(replace(request, memory_bytes=request.memory_bytes + size))
        source.received += needed
        source.capacity += 1
        source.reserved += size
        return True

    @contextmanager
    def _fund(self, needed, short, *, source=None, now=None, purpose=None):
        """Stage whole slots, publishing the changes only if the complete grant succeeds."""
        donors = self.members
        if any(value > 0 for value in short.values()):
            # Prefer the deepest shared constrained branch. Stable for equal ranks.
            def rank(donor):
                return sum(short.get(n, 0) > 0 for n in donor.run._group._path)
            donors = sorted(donors, key=rank, reverse=True)
        plan = []
        remaining = needed
        with ExitStack() as held:
            for donor in donors:
                if source is not None and (donor.upstream is source or not donor.upstream
                                           or not donor.upstream.depth):
                    continue
                if not donor.changed.acquire(blocking=False):
                    continue
                spare = 0
                try:
                    spare = donor.spare_slots(now)
                finally:
                    if not spare:
                        donor.changed.release()
                if not spare:
                    continue
                held.callback(donor.changed.release)
                width = donor.slot
                count = min(spare, (remaining + width - 1) // width)
                amount = count * width
                plan.append((donor, count, amount))
                for node in donor.run._group._path:
                    if node in short:
                        short[node] -= amount
                remaining -= amount
                if remaining <= 0:
                    break
            if remaining > 0 or any(value > 0 for value in short.values()):
                yield False
                return

            # No eviction, I/O or client callbacks. Resize all reservations before
            # publishing queue limits. Round donors up to whole slots only.
            previous = []
            try:
                for donor, _, amount in plan:
                    lease = donor.lease
                    request = lease.request
                    lease.resize(replace(request, memory_bytes=request.memory_bytes - amount))
                    previous.append((lease, request))
                yield True
            except BaseException:
                for lease, request in reversed(previous):
                    lease.resize(request)
                raise
            for donor, count, amount in plan:
                donor.return_slots(count, purpose)
                if source is None:
                    self.reclaimed += amount
                else:
                    donor.upstream.released += amount
            self.members.rotate(-1)
