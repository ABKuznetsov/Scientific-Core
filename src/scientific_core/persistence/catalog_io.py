"""Bounded canonical v1 metadata streams for portable and embedded journals."""
from contextlib import contextmanager
from hashlib import sha256
from struct import Struct

from .. import platform_storage
from ..commands.checkpoint import _canonical
from ..transport.chunks import ChunkManifest, ChunkRef, _ref
from ..transport.disk import _checkpoint
from ..transport.memory import _allocation, _hold_payload
from .journal import JournalInvalid
from .streaming import _Reader

_PREFIX = Struct(">8sQ32s")
_MAGIC = b"SCPROJ01"
_MAX_INDEX = 32 << 20


def check_limit(limit, size=0):
    if limit is not None:
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a nonnegative catalog byte limit.")
        if size > limit:
            raise MemoryError("Encoded project catalog exceeds the configured limit.")


class _Bounded:
    """Limit lookahead to the index. The following bytes belong to the journal."""
    def __init__(self, stream, size):
        self.stream = stream
        self.left = size

    def read(self, n):
        block = self.stream.read(min(n, self.left))
        self.left -= len(block)
        return block

    def tell(self):
        return self.stream.tell()


@contextmanager
def index_reader(stream, limit):
    prefix = stream.read(_PREFIX.size)
    if len(prefix) != _PREFIX.size:
        raise JournalInvalid("Incomplete project header.")
    magic, size, digest = _PREFIX.unpack(prefix)
    if magic != _MAGIC or size > _MAX_INDEX:
        raise JournalInvalid("Unsupported or oversized project index.")
    check_limit(limit, _PREFIX.size + size)
    capacity = min(65536, max(64, size + 1))
    task = _allocation.get()
    if task is not None:
        capacity = min(capacity, task.available // 6)
        if capacity < 64:
            raise MemoryError("Catalog recovery needs 384 bytes of working memory.")
    with _hold_payload(None, 6 * capacity):
        source = _Bounded(stream, size)
        reader = _Reader(source, capacity)
        yield reader, digest.hex(), size + _PREFIX.size
        if reader.finish() != digest.hex() or source.left:
            raise JournalInvalid("Invalid project index checksum.")


def read_manifests(reader, store, blocks):
    """Intern physical descriptors across revisions. Preserve order and repetitions."""
    reader.expect("[")
    if reader.take("]"):
        return
    while True:
        reader.expect("[1,")
        ref = _ref(*reader.value())
        reader.expect(",")
        parts = []
        for codec, raw, physical in reader.rows():
            logical, raw_size = raw
            key, size = physical
            if type(raw_size) is not int or type(size) is not int:
                raise JournalInvalid("Invalid block size.")
            first = blocks.get(key)
            if first is not None and first.stored.size != size:
                raise JournalInvalid("Inconsistent physical sizes.")
            # A physical digest alone is insufficient. Reuse only a fully
            # validated description with exactly the same decoding semantics.
            if (first is not None and first.codec == codec and first.logical.size == raw_size
                    and first.logical.fingerprint.sha256 == logical):
                parts.append(first)
                continue
            stored = first.stored if first is not None else _ref(key, size)
            block = ChunkRef(stored if codec == "raw" and raw == physical else _ref(logical, raw_size), stored, codec)
            store._validate_block(block)
            if first is None:
                blocks[key] = block
            parts.append(block)
        reader.expect("]")
        yield ChunkManifest(ref, tuple(parts))
        if reader.take("]"):
            return
        reader.expect(",")


def _records(items, prior, encode):
    for i, item in enumerate(items):
        if prior or i:
            yield b","
        if encode is None:
            yield from item._parts()
        else:
            yield _canonical(encode(item))


def _write(output, block):
    if output.write(block) != len(block):
        raise OSError("Incomplete catalog write.")


class Header:
    """Replayable plan. Appending reuses two verified spans of the previous catalog."""

    def __init__(self, head, sizes, manifests, sources, declaration, *, previous=None, limit=None):
        self.head, self.sizes = head, sizes
        self.manifests, self.sources = tuple(manifests), tuple(sources)
        self.declaration = declaration
        self.previous = previous
        self.size = _PREFIX.size if previous is None else previous.start
        self.digest = None
        digest = sha256()

        def measure(parts):
            for i, part in enumerate(parts):
                if i % 256 == 0:
                    _checkpoint()
                self.size += len(part)
                if self.size > _MAX_INDEX + _PREFIX.size:
                    raise ValueError("Project index exceeds the format limit.")
                check_limit(limit, self.size)
                if previous is None:
                    digest.update(part)

        measure(self._objects())
        self.manifest_end = (self.size if previous is None else
                             previous.manifest_end + self.size - previous.start)
        measure(self._arrays())
        if previous is None:
            self.digest = digest.digest()

    def _objects(self):
        old = self.previous
        if self.head is None:
            yield b"[null,["
        elif old is None:
            yield b"[[" + _canonical(self.head.decode("ascii")) + b",["
            for i, size in enumerate(self.sizes):
                yield (b"," if i else b"") + str(size).encode("ascii")
            yield b"]],["
        yield from _records(self.manifests, old is not None and old.manifests, None)

    def _arrays(self):
        old = self.previous
        if old is None:
            yield b"],["
        yield from _records(self.sources, old is not None and old.declarations, self.declaration)
        if old is None:
            yield b"]]"

    def _stream(self, prior, window):
        old = self.previous
        if old is None:
            yield from self._objects()
            yield from self._arrays()
            return
        expected = bytes.fromhex(old.file_id)
        if prior.read(_PREFIX.size) != _PREFIX.pack(_MAGIC, old.start - _PREFIX.size, expected):
            raise JournalInvalid("Catalog changed before extension.")
        original = sha256()

        def span(count):
            while count:
                _checkpoint()
                chunk = prior.read(min(count, window))
                if not chunk:
                    raise JournalInvalid("Truncated catalog.")
                original.update(chunk)
                yield chunk
                count -= len(chunk)

        yield from span(old.manifest_end - _PREFIX.size)
        yield from self._objects()
        yield from span(old.start - old.manifest_end - 2)
        yield from self._arrays()
        yield from span(2)
        if prior.read(1) or original.digest() != expected:
            raise JournalInvalid("Invalid previous catalog checksum.")

    def write(self, stream, prior=None):
        task = _allocation.get()
        window = 65536 if task is None else max(1, min(65536, task.available // 3))
        with _hold_payload(None, 3 * window):
            actual = _PREFIX.size
            digest = sha256()
            _write(stream, bytes(_PREFIX.size))
            buf = bytearray()
            for part in self._stream(prior, window):
                actual += len(part)
                if actual > self.size:
                    raise JournalInvalid("Catalog exceeded measured size.")
                digest.update(part)
                if len(buf) + len(part) > window:
                    _checkpoint()
                    _write(stream, buf)
                    buf.clear()
                if len(part) > window:
                    _write(stream, part)
                else:
                    buf.extend(part)
            _write(stream, buf)
            if actual != self.size or self.digest is not None and digest.digest() != self.digest:
                raise JournalInvalid("Catalog changed during serialization.")
            self.digest = digest.digest()
            stream.seek(0)
            _write(stream, _PREFIX.pack(_MAGIC, actual - _PREFIX.size, self.digest))
            stream.seek(actual)

    def verify_stage(self, stream):
        platform_storage.sync_file(stream)
        stream.seek(0)
        if stream.read(_PREFIX.size) != _PREFIX.pack(_MAGIC, self.size - _PREFIX.size, self.digest):
            raise OSError("Catalog prefix failed readback.")
        digest = sha256()
        task = _allocation.get()
        window = 65536 if task is None else max(1, min(65536, task.available))
        with _hold_payload(None, window):
            while True:
                _checkpoint()
                block = stream.read(window)
                if not block:
                    break
                digest.update(block)
                del block
        if stream.tell() != self.size or digest.digest() != self.digest:
            raise OSError("Catalog failed readback.")
