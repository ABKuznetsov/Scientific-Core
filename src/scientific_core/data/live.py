"""Bounded before-images for concurrently published FIFO pages and their index."""
from struct import Struct

from ..lifecycle import ScopeClosed
from .fifo import _Tree, _merge
from .series import _check


class _History:
    """One saved physical slot and at most one path of packed records per replacement."""

    def __init__(self, owner, first, count, limit):
        self.owner = owner
        self.free = list(range(first, first+count))
        self.capacity = count
        self.limit = limit
        self.versions = {}
        self.node = Struct("=" + owner._fmt + "q" + owner._fmt + "qB")
        self.ends = Struct("=" + owner._fmt*2)

    def pin(self):
        ring = self.owner
        version = self.versions.get(ring._stop)
        if version is None:
            if len(self.versions) == self.limit:
                ring._deny("generations")
            version = _Version(self)
            self.versions[ring._stop] = version
        version.readers += 1
        return version

    def release(self, version):
        version.readers -= 1
        if version.readers:
            return
        version._trees = ()  # Break the version / per-channel index cycle immediately.
        if not self.versions:
            return
        del self.versions[version._stop]
        for p, (slot, _) in version.saved.items():
            if not any(v.saved.get(p, (None,))[0] == slot for v in self.versions.values()):
                self.free.append(slot)
        version.clear()

    def clear(self):
        for version in self.versions.values():
            version.clear()
        self.versions.clear()
        self.free.clear()

    def _pack_node(self, k):
        return b"".join(self.node.pack(*tree.get(k)) for tree in self.owner._trees)

    def can_replace(self, pages):
        """Check reader contention without allocating before-images or recording a refusal."""
        left = len(self.free)
        if self.versions and len(pages) > left:
            for page in pages:
                p = page % self.owner._pages
                if any(v.needs(p) for v in self.versions.values()):
                    left -= 1
                    if left < 0:
                        return False
        return True

    def needed(self, positions):
        """Check admission under the routing lock, including any late readers."""
        if not self.versions:
            return {}
        changes = {}
        for p in positions:
            readers = [v for v in self.versions.values() if v.needs(p)]
            if readers:
                changes[p] = readers
                if len(changes) > len(self.free):
                    self.owner._deny("retained_pages")
        return changes

    def prepare(self, positions, slots, nodes):
        """Only the producer changes the native index. Pack paths outside the routing lock."""
        ring = self.owner
        for i, p in enumerate(positions):
            if not i % 64:
                _check()
            ends = b"".join(self.ends.pack(t.ends[2*p], t.ends[2*p+1]) for t in ring._trees)
            slots[p] = (ring._slots[p], ends)
            k = ring._trees[0].base + p
            while k > 1 and k not in nodes:
                nodes[k] = self._pack_node(k)
                k //= 2

    def retain(self, changes, slots, nodes):
        """Under the publication lock. Share before-images across all interested stops."""
        if not changes:
            return {}
        paths = {}
        for p, versions in changes.items():
            for v in versions:
                path = paths.setdefault(v, {})
                k = self.owner._trees[0].base + p
                while k not in v.nodes and k not in path:  # root is always pinned
                    path[k] = nodes[k]
                    k //= 2
        replacements = {p:self.free[-i] for i,p in enumerate(changes, 1)}
        try:
            for v, path in paths.items():
                v.nodes.update(path)
            for p, versions in changes.items():
                for v in versions:
                    v.saved[p] = slots[p]
        except BaseException:
            for v, path in paths.items():
                for k in path:
                    v.nodes.pop(k, None)
            for p, versions in changes.items():
                for v in versions:
                    v.saved.pop(p, None)
            raise
        del self.free[-len(changes):]
        return replacements


class _Version:
    """Only overwritten paths diverge. Unchanged subtrees remain in the native index."""

    def __init__(self, history):
        self.history = history
        ring = self.owner = history.owner
        self.readers = 0
        self._stop = ring._stop
        self._floor = ring._floor
        self._capacity, self._batch = ring._capacity, ring._batch
        self._clock, self._group, self._token = ring._clock, ring._group, ring._token
        self._names, self._fmt = ring._names, ring._fmt
        self._size, self._pages = ring._size, ring._pages
        self._stride, self._mask, self._length = ring._stride, ring._mask, ring._length
        self.first_page = max(self._floor, self._stop-self._capacity)//self._size
        self.page_count = (self._stop-1)//self._size - self.first_page + 1
        self.saved = {}
        self.nodes = {1:history._pack_node(1)}
        self._trees = tuple(_Index(self, j) for j in range(len(ring._trees)))

    @property
    def _file(self):
        return self.owner._file

    def _open(self):
        self.owner._open()
        if not self.readers:
            raise ScopeClosed("Stream generation expired.")

    def clear(self):
        self.saved.clear()
        self.nodes.clear()

    def needs(self, p):
        return p not in self.saved and (p-self.first_page) % self._pages < self.page_count

    def _slot(self, p):
        with self.owner._lock:
            self._open()
            saved = self.saved.get(p)
            return saved[0] if saved else self.owner._slots[p]

    def _page(self, page):
        return self.owner._read_slot(self._slot(page % self._pages))


class _Index:
    """A short routing lock per query. Never hold it for a curve or operator."""
    special = _Tree.special

    def __init__(self, version, j):
        self.version = version
        self.j = j
        tree = version.owner._trees[j]
        self.base, self.stride, self.pairs = tree.base, tree.stride, tree.pairs

    def get(self, k):
        v = self.version
        with v.owner._lock:
            v._open()
            record = v.nodes.get(k)
            if record is None:
                return v.owner._trees[self.j].get(k)
        node = v.history.node
        return node.unpack_from(record, self.j*node.size)

    def end(self, i):
        v = self.version
        with v.owner._lock:
            v._open()
            saved = v.saved.get(i//2)
            if saved is None:
                return v.owner._trees[self.j].ends[i]
        ends = v.history.ends
        return ends.unpack_from(saved[1], self.j*ends.size)[i % 2]

    def aligned(self, start, end, nodes):
        v = self.version
        with v.owner._lock:
            v._open()
            if not v.saved or all(node//2 not in v.nodes for node in nodes):
                return v.owner._trees[self.j].aligned(start, end, nodes)
            best = self.get(nodes[0]//2)
            for node in nodes[1:]:
                best = _merge(best, self.get(node//2))
            return *best[:4], self.end(start), self.end(end)

    @property
    def offsets(self):
        with self.version.owner._lock:
            self.version._open()
            return self.version.owner._trees[self.j].offsets
