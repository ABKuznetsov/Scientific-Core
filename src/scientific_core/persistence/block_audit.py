"""Full digest checks with bounded physical reads scoped to a single audit."""
from collections import OrderedDict
from contextlib import ExitStack
from hashlib import sha256

from .. import platform_storage
from ..runtime.diagnostics import _counters
from ..transport.chunks import ChunkResolver, ChunkStore, _checkpoint
from ..transport.memory import _hold_payload


class _Audit:
    def __init__(self, store, cache, window):
        self.store = store
        self.capacity = cache
        self.window = window
        self.cached = OrderedDict()
        self.size = self.reused = self.read = self.calls = 0
        self.metrics = _counters()

    def _accept(self, block, data):
        self.read += 1
        cost = len(data) + 160
        if cost <= self.capacity:
            while self.size + cost > self.capacity:
                self.size -= len(self.cached.popitem(last=False)[1]) + 160
            self.cached[block] = bytes(data)
            self.size += cost
        if self.metrics is not None:
            self.metrics.blocks += 1
            self.metrics.stored_bytes += block.stored.size
            self.metrics.decoded_bytes += len(data)

    def _range(self, blocks, start, digest):
        # Only contiguous raw extents. Authenticate every constituent before
        # adding it to the logical digest, including the last short extent.
        offsets = self.store.offsets
        offset = offsets[blocks[start].stored]
        end, size = start, 0
        while end < len(blocks):
            block = blocks[end]
            if (block.codec != "raw" or size+block.stored.size > self.window
                    or offsets[block.stored] != offset+size or block in self.cached):
                break
            self.store._validate_block(block)
            if end % 256 == 0:
                _checkpoint()
            end += 1
            size += block.stored.size
        if end <= start + 1:
            return start
        raw = memoryview(platform_storage.read_at(self.store.reader, size, offset))
        if len(raw) != size:
            raise ValueError("Truncated block range.")
        self.calls += 1
        pos = 0
        for i in range(start, end):
            _checkpoint()
            block = blocks[i]
            part = raw[pos:pos+block.stored.size]
            if sha256(part).hexdigest() != block.stored.fingerprint.sha256:
                raise ValueError("Corrupt raw block.")
            self._accept(block, part)
            digest.update(part)
            pos += len(part)
        return end

    def verify(self, owner, manifest):
        self.store._validate(manifest)
        digest = sha256()
        blocks = manifest.blocks
        i = 0
        while i < len(blocks):
            _checkpoint()
            block = blocks[i]
            data = self.cached.get(block) if self.capacity else None
            if data is not None:
                self.reused += 1
                self.cached.move_to_end(block)
            else:
                if self.window and block.codec == "raw":
                    end = self._range(blocks, i, digest)
                    if end > i:
                        i = end
                        continue
                self.store._validate_block(block)
                data = self.store._decode_block(block)
                self.calls += 1
                self._accept(block, data)
            digest.update(data)
            del data
            i += 1
        _checkpoint()
        ref = manifest.logical
        if digest.hexdigest() != ref.fingerprint.sha256:
            raise ValueError("Invalid logical object order.")
        if self.metrics is not None:
            self.metrics.logical_hash_bytes += ref.size
        if ref not in owner._verified:
            owner._verified[ref] = (manifest, manifest._digest())


def verify_many(index, refs=None, *, resolver=None, budget=None):
    """Owned packed file or locked embedded store. Never bypass a supplied provider."""
    from .project_file import _PackedStore
    store = (resolver or index.resolver)._store
    selected = index.manifests if refs is None else None
    if selected is None:
        selected = []
        for ref in refs:
            _checkpoint()
            owner = resolver or index.catalog._resolve(ref)
            if type(owner) is not ChunkResolver or owner._store is not store or type(store) not in (
                    ChunkStore, _PackedStore):
                owner.verify(ref)
                continue
            selected.append(owner._manifest(ref))

    peak = uses = total = 0
    for manifest in selected:
        uses += len(manifest.blocks)
        total += manifest.logical.size
        for i, block in enumerate(manifest.blocks):
            if not i % 1024:
                _checkpoint()
            peak = max(peak, block.read_buffer_bytes)
    cache = min(4 << 20, total + uses*160) if uses > len(index.blocks) else 0
    window = min(256 << 10, total) if type(store) is _PackedStore and uses > 1 else 0
    with ExitStack() as stack:
        # Existing block reads belong to the store/task. A history-only host
        # pays for optional acceleration but never becomes a new block limit.
        stack.enter_context(_hold_payload(store._budget, peak))
        for extra, extent in ((cache, window), (cache, 0), (0, 0)):
            try:
                stack.enter_context(_hold_payload(store._budget or budget, extra + extent))
                break
            except MemoryError:
                if not extra and not extent:
                    raise
        audit = _Audit(store, extra, extent)
        for manifest in selected:
            owner = resolver or index.catalog._resolve(manifest.logical)
            audit.verify(owner, manifest)
        _checkpoint()
        if audit.metrics is not None:
            audit.metrics.reused_blocks += audit.reused
        return dict(objects=len(selected), logical_bytes=total, blocks_read=audit.read,
                    blocks_reused=audit.reused, read_calls=audit.calls)
