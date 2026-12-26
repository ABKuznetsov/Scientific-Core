"""Fixed-window decoding for session records larger than the JSON reader window."""

from base64 import b64decode, b64encode
from contextlib import closing
from hashlib import sha256
from io import BytesIO, StringIO
import json
import re

from ..identity import ContentFingerprint
from ..transport.disk import _checkpoint


_ESCAPE = re.compile(r'["\\\x00-\x1f]')


def _text(reader):
    """Decode a long JSON string, keeping escaped surrogate pairs together."""
    reader.expect('"')
    with StringIO() as output:
        while True:
            match = _ESCAPE.search(reader.buffer, reader.pos)
            if match is None:
                output.write(reader.buffer[reader.pos:])
                reader.pos = len(reader.buffer)
                if reader.eof:
                    raise ValueError("Unterminated JSON string.")
                reader.fill()
                continue
            output.write(reader.buffer[reader.pos:match.start()])
            reader.pos = match.start()
            if reader.take('"'):
                return output.getvalue()
            if match[0] != '\\':
                raise ValueError("Control character in JSON string.")
            if len(reader.buffer) - reader.pos < 12 and not reader.eof:
                reader.fill()
            token = reader.buffer[reader.pos:reader.pos + 12]
            n = 6 if token.startswith('\\u') else 2
            if (n == 6 and token[6:8] == '\\u' and 0xd800 <= int(token[2:6], 16) <= 0xdbff
                    and 0xdc00 <= int(token[8:12], 16) <= 0xdfff):
                n = 12
            output.write(json.loads('"' + token[:n] + '"'))
            reader.pos += n


def _blocks(reader):
    """Consume one canonical base64 string. Only the last quartet can be padded."""
    while True:
        end = reader.buffer.find('"', reader.pos)
        if end >= 0:
            data = reader.buffer[reader.pos:end]
            reader.pos = end + 1
            if len(data) % 4:
                raise ValueError("Truncated base64 quartet.")
            if data:
                decoded = b64decode(data, validate=True)
                if b64encode(decoded) != data.encode("ascii"):
                    raise ValueError("Noncanonical base64 padding.")
                yield decoded
            return
        if reader.eof:
            raise ValueError("Unterminated base64 payload.")
        # Leave at least one quartet until we have seen the closing quote.
        n = max(0, (len(reader.buffer) - reader.pos - 4) // 4 * 4)
        if n:
            data = reader.buffer[reader.pos:reader.pos + n]
            if '=' in data:
                raise ValueError("Invalid interior base64 padding.")
            reader.pos += n
            yield b64decode(data, validate=True)
        reader.fill()


def _reread(reader, offset, length):
    """Packed commands lack a fingerprint. Revisit only that field after identifying it."""
    source = reader.source
    resume = source.tell()
    try:
        source.seek(offset)
        while length:
            _checkpoint()
            n = min(length, reader.capacity // 4 * 4)
            chunk = source.read(n)
            if len(chunk) != n:
                raise ValueError("Payload changed during recovery.")
            length -= n
            yield b64decode(chunk, validate=True)
    finally:
        source.seek(resume)


class Record:
    """Parse only oversized rows here. Share accepted and pending revision payloads."""

    def __init__(self, reader):
        self.reader = reader
        self.pending = {}
        self.pending_size = 0

    def _binary(self, revision, fingerprint=None):
        reader = self.reader
        history = reader.history
        reader.expect('"')
        blocks = _blocks(reader)
        original = None
        remaining = None
        if revision and history is not None:
            if fingerprint is None and (history._inline or history._parameters or self.pending):
                start = reader.offset()
                digest = sha256()
                for block in blocks:
                    digest.update(block)
                fingerprint = ContentFingerprint("raw-bytes-v1", digest.hexdigest())
                blocks = _reread(reader, start, reader.offset() - start - 1)
            if fingerprint in history._inline:
                original = history._inline[fingerprint].snapshot.payload
            elif fingerprint in history._parameters:
                original = history._parameters[fingerprint].payload
            elif fingerprint in self.pending:
                original = self.pending[fingerprint]
            if history._limit is not None:
                remaining = history._limit - history._unique - self.pending_size
            if history._memory is not None:
                host = history._memory.host
                with host._lock:
                    free = host._critical_capacity(()) - self.pending_size
                remaining = free if remaining is None else min(remaining, free)

        digest = sha256()
        size = 0
        with closing(blocks), BytesIO() as output:
            for block in blocks:
                if reader.metrics is not None:
                    reader.metrics.blocks += 1
                    reader.metrics.decoded_bytes += len(block)
                    if original is not None:
                        reader.metrics.reused_blocks += 1
                if original is not None:
                    if not original.startswith(block, size):
                        raise ValueError("Conflicting bytes for a shared payload.")
                else:
                    if remaining is not None and size + len(block) > remaining:
                        raise MemoryError("Inline history byte limit exceeded.")
                    output.write(block)
                    digest.update(block)
                size += len(block)
            if original is not None:
                if size != len(original):
                    raise ValueError("Truncated shared payload.")
                return original
            actual = ContentFingerprint("raw-bytes-v1", digest.hexdigest())
            if fingerprint is not None and fingerprint != actual:
                raise ValueError("Content fingerprint mismatch.")
            payload = output.getvalue()
        if revision:
            self.pending[actual] = payload
            self.pending_size += size
        return payload

    def value(self, revision=False):
        reader = self.reader
        if reader.take('{'):
            result = {}
            if reader.take('}'):
                return result
            while True:
                key = reader.value(record=self)
                if type(key) is not str or key in result:
                    raise ValueError("Invalid or duplicate JSON key.")
                reader.expect(':')
                if key == 'bytes':
                    value = self._binary(revision)
                elif key == 'payload' and 'fingerprint' in result:
                    fingerprint = result['fingerprint']
                    if type(fingerprint) is not list or len(fingerprint) != 2:
                        raise ValueError("Malformed content fingerprint.")
                    value = self._binary(revision, ContentFingerprint(*fingerprint))
                else:
                    value = reader.value(record=self, revision=revision or key == "ObjectRevision")
                result[key] = value
                if reader.take('}'):
                    return result
                reader.expect(',')
        if reader.take('['):
            result = []
            if reader.take(']'):
                return result
            while True:
                result.append(reader.value(record=self, revision=revision))
                if reader.take(']'):
                    return result
                reader.expect(',')
        if reader.buffer.startswith('"', reader.pos):
            return _text(reader)
        raise ValueError("Malformed or oversized JSON scalar.")
