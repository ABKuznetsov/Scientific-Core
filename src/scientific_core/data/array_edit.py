"""Immutable, block-local drafts. Only finalization can mint a logical DataRef."""
from bisect import bisect_left
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from hashlib import sha256
from sys import maxsize

from ..identity import ContentFingerprint
from ..runtime.diagnostics import _counters, _phase
from ..transport.cache import CachePolicy
from ..transport.chunks import ChunkManifest, ChunkRef, ChunkStore
from ..transport.memory import _hold_payload, _task_memory
from .arrays import ChunkedArray, _checkpoint


_PROFILE = "chunk-tree-v1"
_EMPTY = sha256(b"E").digest()


def _leaf(index, count, block):
    raw, stored = block.logical, block.stored
    prefix = f"L{index}:{count}:{block.codec}:{raw.size}:{stored.size}:".encode("ascii")
    return sha256(prefix + raw.fingerprint.raw_sha256 + stored.fingerprint.raw_sha256).digest()


def _branch(left, right):
    return sha256(b"B" + left + right).digest()


def _fingerprint(tree):
    return ContentFingerprint(_PROFILE, (_EMPTY if tree is None else tree.digest).hex())


@dataclass(frozen=True, slots=True)
class BlockProof:
    """A position proof for a physical reference. The caller supplies the trusted root."""
    index: int
    count: int
    block: ChunkRef
    siblings: tuple[bytes, ...]

    def verify(self, root):
        """Check order, shape and identity against a separately retained root."""
        if (type(root) is not ContentFingerprint or root.profile != _PROFILE
                or type(self.index) is not int or type(self.count) is not int
                or not 0 <= self.index < self.count <= maxsize or type(self.block) is not ChunkRef
                or type(self.siblings) is not tuple):
            raise ValueError("Invalid block proof or root.")
        lo, hi = 0, self.count
        path = []
        while hi - lo > 1:
            mid = (lo + hi) // 2
            path.append(self.index < mid)
            if self.index < mid:
                hi = mid
            else:
                lo = mid
        if len(path) != len(self.siblings):
            raise ValueError("Incorrect block proof length.")
        digest = _leaf(self.index, self.count, self.block)
        for left, other in zip(reversed(path), reversed(self.siblings)):
            if type(other) is not bytes or len(other) != 32:
                raise ValueError("Invalid sibling digest.")
            digest = _branch(digest, other) if left else _branch(other, digest)
        if digest != root.raw_sha256:
            raise ValueError("Block proof does not match the trusted root.")
        return self.block


@dataclass(frozen=True, slots=True)
class DraftSlice:
    """Packed in source order. The tree root deliberately carries no logical DataRef."""
    root: ContentFingerprint
    shape: tuple[int, ...]
    payload: bytes


@dataclass(frozen=True, slots=True)
class FinalizePlan:
    source_blocks: int
    changed_blocks: tuple[int, ...]
    stored_bytes: int
    decoded_bytes: int
    working_bytes: int


@dataclass(frozen=True, slots=True, eq=False)
class _Node:
    digest: bytes
    block: ChunkRef | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None

    def check(self, lo, hi, count):
        digest = (_leaf(lo, count, self.block) if hi - lo == 1
                  else _branch(self.left.digest, self.right.digest))
        if digest != self.digest:
            raise ValueError("Corrupt array block tree.")
        if (metrics := _counters()) is not None:
            metrics.tree_checks += 1


def _build(blocks, lo, hi, *, old=None, indices=(), edits=None, start=0, stop=0):
    """Split at the midpoint. Copy only the union of paths to changed leaves."""
    if old is not None and start == stop:
        return old
    _checkpoint()
    if (metrics := _counters()) is not None:
        metrics.tree_nodes += 1
    if hi - lo == 1:
        block = blocks[lo] if old is None else edits[lo]
        return _Node(_leaf(lo, len(blocks), block), block)
    mid = (lo + hi) // 2
    split = bisect_left(indices, mid, start, stop)
    left = _build(blocks, lo, mid, old=old and old.left, indices=indices, edits=edits, start=start, stop=split)
    right = _build(blocks, mid, hi, old=old and old.right, indices=indices, edits=edits, start=split, stop=stop)
    return _Node(_branch(left.digest, right.digest), left=left, right=right)


def _flatten(node, lo, hi, count):
    _checkpoint()
    node.check(lo, hi, count)
    if hi - lo == 1:
        yield node.block
    else:
        mid = (lo + hi) // 2
        yield from _flatten(node.left, lo, mid, count)
        yield from _flatten(node.right, mid, hi, count)


def _patch_bytes(block):
    size = block.logical.size
    compressed = size + size // 100 + 64 if block.codec == "zlib" else 0
    # Original, mutable overlay, frozen copy, encoded bytes and a bounded file copy.
    return max(block.read_buffer_bytes, 3 * size + compressed + min(1024**2, compressed or size))


@contextmanager
def _workspace(store, size):
    # The complete reservation precedes I/O, including for stores without a local budget.
    with _hold_payload(store._budget, size), _task_memory(store._budget, size):
        yield


@dataclass(frozen=True, slots=True, eq=False)
class ArrayDraft:
    """A persistent edit of a verified base. Obtain via begin_edit()."""
    _array: ChunkedArray = field(repr=False)
    _tree: _Node | None = field(repr=False)
    root: ContentFingerprint
    _guard: Callable = field(repr=False)

    @classmethod
    def _begin(cls, array, guard=_checkpoint):
        store, manifest = array._store, array._manifest
        if type(store) is not ChunkStore:
            raise TypeError("Editing requires a writable file-backed ChunkStore.")
        guard()
        store._validate(manifest)
        blocks = manifest.blocks
        with _phase("array_index"):
            if array._verified_manifest is not manifest:
                peak = max((b.read_buffer_bytes for b in blocks), default=0)
                with _workspace(store, peak):
                    for data in store.iter_blocks(manifest, policy=CachePolicy.BYPASS):
                        if (metrics := _counters()) is not None:
                            metrics.logical_hash_bytes += len(data)
                        del data
                array._verified_manifest = manifest
            tree = _build(blocks, 0, len(blocks)) if blocks else None
            guard()
            return cls(array, tree, _fingerprint(tree), guard)

    def _check(self):
        self._guard()
        self._array._store._validate(self._array._manifest)
        if self.root != _fingerprint(self._tree):
            raise ValueError("Array draft root mismatch.")

    def _lookup(self, index, siblings=None, checked=None):
        node = self._tree
        lo, hi = 0, len(self._array._manifest.blocks)
        count = hi
        if type(index) is not int or not 0 <= index < count:
            raise IndexError("Block index outside draft.")
        while hi - lo > 1:
            if checked is None or node not in checked:
                node.check(lo, hi, count)
                if checked is not None:
                    checked.add(node)
            mid = (lo + hi) // 2
            if index < mid:
                if siblings is not None:
                    siblings.append(node.right.digest)
                node, hi = node.left, mid
            else:
                if siblings is not None:
                    siblings.append(node.left.digest)
                node, lo = node.right, mid
        node.check(lo, hi, count)
        return node.block

    def proof(self, index):
        """Return a checked path without opening a payload file."""
        self._check()
        siblings = []
        block = self._lookup(index, siblings)
        self._check()
        return BlockProof(index, len(self._array._manifest.blocks), block, tuple(siblings))

    def plan(self, region):
        """Plan a packed read of the current tree without payload I/O."""
        self._check()
        return self._array._plan(region, block_at=self._selector({}))[0]

    def _selector(self, blocks):
        checked = set()

        def select(index):
            block = blocks[index] = self._lookup(index, checked=checked)
            return block

        return select

    def _prepare(self, region):
        self._check()
        blocks = {}
        plan, runs, _ = self._array._plan(region, block_at=self._selector(blocks))
        peak = max(map(_patch_bytes, blocks.values()), default=0)
        return replace(plan, working_bytes=peak), runs, blocks

    def plan_patch(self, region):
        """Return cold read costs and the peak work reservation excluding caller input."""
        return self._prepare(region)[0]

    def _read_block(self, index, block):
        manifest = self._array._manifest
        if block != manifest.blocks[index]:
            manifest, index = ChunkManifest(block.logical, (block,)), 0
        return self._array._store.read_block(manifest, index, policy=CachePolicy.BYPASS)

    def read(self, region):
        """Verify the selected paths and physical blocks before exposing a draft slice."""
        self._check()
        blocks = {}

        def acquire(index):
            return nullcontext(self._read_block(index, blocks[index]))

        shape, payload = self._array._packed(region, acquire, block_at=self._selector(blocks))
        self._check()
        return DraftSlice(self.root, shape, payload)

    def patched(self, region, payload):
        """Return a new private tree. No logical reference or project state is published."""
        with _phase("array_patch"):
            plan, runs, selected = self._prepare(region)
            if type(payload) is not bytes or len(payload) != plan.output_bytes:
                raise ValueError("Expected exactly the packed replacement bytes.")
            array = self._array
            edits = {}
            with _workspace(array._store, plan.working_bytes):
                for index, first, stop in runs.intersections(array._ends):
                    _checkpoint()
                    block = selected[index]
                    data = self._read_block(index, block)
                    target = array._overlay(index, runs, first, stop, payload, data)
                    if target != data:
                        edits[index] = array._store.write((bytes(target),), codec=block.codec).blocks[0]
                        if (metrics := _counters()) is not None:
                            metrics.patch_copy_bytes += len(target)
                    del data, target
            if not edits:
                self._check()
                return self
            base = array._manifest.blocks
            tree = _build(base, 0, len(base), old=self._tree, indices=tuple(edits), edits=edits, stop=len(edits))
            self._check()
            return ArrayDraft(array, tree, _fingerprint(tree), self._guard)

    def _final_plan(self):
        self._check()
        base = self._array._manifest
        count = len(base.blocks)
        blocks = tuple(_flatten(self._tree, 0, count, count)) if count else ()
        changed = []
        stored = decoded = peak = 0
        for index, (original, block) in enumerate(zip(base.blocks, blocks, strict=True)):
            _checkpoint()
            if block.logical.size != original.logical.size:
                raise ValueError("Array draft changed a block boundary.")
            if block != original:
                changed.append(index)
            for entry in ((original, block) if block != original else (original,)):
                self._array._store._validate_block(entry)
                peak = max(peak, entry.read_buffer_bytes)
                stored += entry.stored.size
                decoded += entry.logical.size
        return FinalizePlan(count, tuple(changed), stored, decoded, peak), blocks

    def plan_finalize(self):
        """Account for a full base scan plus the distinct changed positions, without file I/O."""
        return self._final_plan()[0]

    def finalize(self):
        """Recheck both versions and return a standard (ArrayDescriptor, ChunkManifest)."""
        array = self._array
        base = array._manifest
        with _phase("array_finalize"):
            plan, blocks = self._final_plan()
            old, new = sha256(), None
            metrics = _counters()
            with _workspace(array._store, plan.working_bytes):
                for index, block in enumerate(blocks):
                    _checkpoint()
                    original = base.blocks[index]
                    changed = block != original
                    if changed and new is None:
                        new = old.copy()
                    data = self._read_block(index, original)
                    old.update(data)
                    if metrics is not None:
                        metrics.logical_hash_bytes += len(data)
                    if new is not None:
                        if changed:
                            del data
                            data = self._read_block(index, block)
                        new.update(data)
                        if metrics is not None:
                            metrics.logical_hash_bytes += len(data)
                    del data
            if old.hexdigest() != base.logical.fingerprint.sha256:
                raise ValueError("Source logical array digest mismatch.")
            if new is None:
                self._check()
                return array.descriptor, base
            updated = replace(base.logical, fingerprint=replace(base.logical.fingerprint, sha256=new.hexdigest()))
            result = replace(array.descriptor, content=updated), ChunkManifest(updated, blocks)
            self._check()
            return result
