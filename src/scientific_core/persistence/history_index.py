"""Read-only command summaries. A page is not a receipt or authority to edit."""
from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import re

from ..identity.keys import NamespaceId, ProjectRevision, _check_identifier
from ..commands.checkpoint import _session_layout
from ..transport.disk import _checkpoint
from ..transport.memory import _allocation, _hold_payload
from .catalog_io import _Bounded
from .journal import JournalInvalid
from .readers import stamp
from .streaming import _Reader, _PROJECT_TAIL, _metadata

_PAGE = 128
_PAGE_BYTES = 320
_STRUCT = re.compile(r'[][{}"]')
_STRING = re.compile(r'["\\]')


# Fast framing for shallow canonical records contained in one window.
# Quoted strings cannot contribute array delimiters. Escapes, deeper arrays
# and split records fall back to the incremental scanner. Possessive matches
# prevent backtracking over arbitrarily long inline data.
def _array_tail():
    token = r'(?:[^][\"]++|"[^"\\]*+")'
    body = token + '*+'
    for _ in range(5):
        body = rf'(?:{token}|\[{body}\])*+'
    return re.compile(body + r'\]')


_ARRAY_TAIL = _array_tail()


def _row(reader):
    reader.expect('[')
    match = _ARRAY_TAIL.match(reader.buffer, reader.pos)
    if match is None:
        _skip(reader, ']')
    else:
        reader.pos = match.end()


@dataclass(frozen=True, slots=True)
class _Page:
    first: int
    count: int
    start: int
    size: int
    digest: str
    base: bool
    linked: bool


@contextmanager
def _window(budget):
    task = _allocation.get()
    size = 65536
    if task:
        size = min(size, task.available // 6)
    if budget is not None and (not task or task.budget is not budget):
        available = budget.usage().available
        size = min(size, available // 6, max(256, available // 12))
    if size < 256:
        raise MemoryError("History scan needs at least 1536 bytes of workspace.")
    with _hold_payload(budget, 6 * size):
        yield size


def _skip(reader, end):
    """Skip an opened container without materializing snapshots, even split strings."""
    ends = [end]
    quoted = escape = False
    while ends:
        if reader.pos == len(reader.buffer):
            reader.fill()
            if reader.eof:
                raise ValueError("Incomplete history record.")
        data, i = reader.buffer, reader.pos
        while i < len(data):
            if escape:
                escape = False
                i += 1
                continue
            match = (_STRING if quoted else _STRUCT).search(data, i)
            if not match:
                i = len(data)
                break
            i = match.end()
            char = data[i-1]
            if char == '"':
                quoted = not quoted
            elif quoted:
                escape = True
            elif char in '[{':
                if len(ends) >= 256:
                    raise ValueError("Excessive history nesting.")
                ends.append(']' if char == '[' else '}')
            elif char != ends.pop():
                raise ValueError("Mismatched history delimiters.")
            elif not ends:
                break
        reader.pos = i


def _pages(reader, base, first, append, linked):
    reader.expect('[')
    if reader.take(']'):
        return first
    while True:
        start = reader.offset()
        reader.begin()
        for count in range(1, _PAGE + 1):
            if count != 1:
                reader.expect(',')
            _row(reader)
            if reader.buffer.startswith(']', reader.pos) or reader.pos == len(reader.buffer):
                # A lookahead may cross the input window. Keep delimiters out of the page hash.
                if reader.pos == len(reader.buffer):
                    reader.fill()
                if reader.buffer.startswith(']', reader.pos):
                    break
        append(_Page(first, count, start, reader.offset()-start, reader.checksum(), base, linked))
        first += count
        if reader.take(']'):
            return first
        reader.expect(',')


def _segment(reader, base, first, append):
    linked = False
    if base:
        reader.expect('{"body":')
        reader.begin()
        reader.expect('{"format":')
        version = reader.value()
        _, plans, linked = _session_layout(version)
        if plans:
            reader.expect(',"plans":[')
            _skip(reader, ']')
        reader.expect(',"project":{"checksum":')
        expected = reader.value()
        reader.expect(',')
        reader.begin(b'{')
        # Accept a candidate boundary only after checking the entire state digest.
        reader.locate(_PROJECT_TAIL)
        _metadata(reader)
        reader.expect('}')
        if reader.checksum() != expected:
            raise ValueError("State checksum mismatch.")
        reader.expect(',"receipts":')
    else:
        reader.expect('{"commands":')
    total = _pages(reader, base, first, append, linked)
    if base:
        reader.expect(',"tasks":[')
        _skip(reader, ']')
        reader.expect('}')
        checksum = reader.checksum()
        reader.expect(',"sha256":')
        if reader.value() != checksum:
            raise ValueError("Checkpoint checksum mismatch.")
        reader.expect('}')
    else:
        reader.expect(',"created":[')
        _skip(reader, ']')
        _skip(reader, '}')
    return total


def _check(stream, entry):
    _checkpoint()
    if stamp(stream) != entry.key[:-1]:
        raise JournalInvalid("Portable history source changed. Reopen the file.")


@contextmanager
def acquire(stream, entry, pool, budget, context=None):
    while not entry.lock.acquire(timeout=.05):
        _checkpoint()
    try:
        with pool._lease_history(entry) if pool is not None else nullcontext():
            yield _build(stream, entry, pool, budget, context)
    finally:
        entry.lock.release()


class _ProgressSource(_Bounded):
    """Report byte progress even when the journal has a single large checkpoint."""
    def __init__(self, stream, length, context, start, total):
        super().__init__(stream, length)
        self.context, self.start, self.total = context, start, total
        self.next_update = stream.tell() + (256 << 10)

    def read(self, n):
        data = super().read(n)
        if self.context is not None and self.tell() >= self.next_update:
            self.context.report(.99 * (self.tell() - self.start) / self.total)
            self.next_update = self.tell() + (256 << 10)
        return data


def _build(stream, entry, pool, budget, context):
    reserved = 0
    try:
        _check(stream, entry)
        if entry.history is not None:
            return entry.history
        pages = []

        def append(page):
            nonlocal reserved
            _checkpoint()
            if pool is not None:
                pool._charge(_PAGE_BYTES)
                reserved += _PAGE_BYTES
            elif budget is not None:
                if not budget._try_acquire(_PAGE_BYTES):
                    raise MemoryError("Insufficient memory for the history index.")
                reserved += _PAGE_BYTES
            pages.append(page)

        index = entry.index
        stream.seek(index.start)
        chain = None
        total = 0
        length_sum = sum(index.lengths)
        with _window(budget) as capacity:
            for i, length in enumerate(index.lengths):
                source = _ProgressSource(stream, length, context, index.start, length_sum)
                reader = _Reader(source, capacity, chain)
                total = _segment(reader, i == 0, total, append)
                chain = reader.finish()
                if source.left:
                    raise ValueError("Truncated history.")
        if chain != index.chain:
            raise ValueError("History chain mismatch.")
        if context is not None:
            context.report(1.)
        result = total, tuple(pages)
        _check(stream, entry)
        if pool is not None:
            with pool._condition:
                pool._check()
                entry.history_bytes = reserved
                entry.history = result
        else:
            entry.history_bytes = reserved
            entry.history = result
        reserved = 0
        return result
    except (ValueError, RecursionError, OverflowError) as exc:
        raise JournalInvalid("Invalid portable history.") from exc
    finally:
        if reserved:
            if pool is None:
                budget._release(reserved)
            else:
                pool._charge(-reserved)


def _revision(reader):
    reader.expect('{"ProjectRevision":{"number":')
    number = reader.value()
    reader.expect(',"project_id":')
    project = reader.value()
    reader.expect('}}')
    return ProjectRevision(project, number)


def _namespace(reader):
    if reader.take('null'):
        return None
    reader.expect('{"NamespaceId":{"value":')
    namespace = NamespaceId(reader.value())
    reader.expect('}}')
    return namespace


def _run_summary(reader, full):
    """Skip parameters, output buffers and maps even on split input windows."""
    if reader.take('null'):
        return None, None
    if not full:
        reader.expect('[')
        namespace = _namespace(reader)
        reader.expect(',')
        run_id = reader.value()
        reader.expect(']')
    else:
        reader.expect('{"ProvenanceRecord":{')
        namespace = None
        while True:
            field = reader.value()
            reader.expect(':')
            if field == "run_id":
                run_id = reader.value()
                _skip(reader, '}')
                reader.expect('}')
                break
            if field == "namespace":
                namespace = _namespace(reader)
            elif reader.take('{'):
                _skip(reader, '}')
            elif reader.take('['):
                _skip(reader, ']')
            else:
                reader.expect('null')
            reader.expect(',')
    _check_identifier(run_id, "Run ID")
    return run_id, namespace


def _apply_summary(reader, base):
    # Deltas and format-1 receipts wrap the full change. Later checkpoints
    # use a compact receipt. Both sort remove and restore_from before the
    # (potentially very large) revisions list.
    reader.expect('{')
    full = reader.take('"ProjectChange":{')
    if not base and not full:
        raise ValueError("Missing project change.")
    reader.expect('"expected":')
    before = _revision(reader)
    reader.expect(',"remove":')
    _row(reader)
    reader.expect(',"restore_from":')
    kind = "apply"
    if not reader.take('null'):
        source = _revision(reader)
        if source.project_id != before.project_id or source.number > before.number:
            raise ValueError("Invalid history restoration target.")
        kind = "restore"
    reader.expect(',"revisions":')
    _row(reader)
    reader.expect(',"run":')
    run = _run_summary(reader, full)
    _skip(reader, '}')
    if full:
        reader.expect('}')
    return kind, before.next(), run


def _summary(reader, base, offset, linked):
    reader.expect('[')
    command = reader.value()
    _check_identifier(command, "Command ID")
    reader.expect(',[')
    kind = reader.value()
    if kind not in ('apply', 'action', 'undo', 'redo'):
        raise ValueError("Unknown command kind.")
    reader.expect(',')
    action = None
    run = None, None
    if kind == 'apply':
        kind, target, run = _apply_summary(reader, base)
        reader.expect('],')
        if base:
            if _revision(reader) != target:
                raise ValueError("History receipt has an inconsistent revision.")
        else:
            reader.expect('null')
    else:
        if kind == 'action':
            action = reader.value()
            _check_identifier(action, "Action ID")
            reader.expect(',')
        target = _revision(reader).next()
        _skip(reader, ']')
        reader.expect(',')
        if base:
            if _revision(reader) != target:
                raise ValueError("History receipt has an inconsistent revision.")
            if kind == 'action' and linked:
                reader.expect(',')
                run = _run_summary(reader, False)
        elif kind == 'action':
            _, actual, run = _apply_summary(reader, False)
            if actual != target:
                raise ValueError("Mismatched action data.")
        else:
            reader.expect('null')
    reader.expect(']')
    return dict(offset=offset, command_id=command, kind=kind, revision=target,
                action_id=action, run_id=run[0], run_namespace=run[1])


def window(stream, entry, history, budget, project_id, before, limit):
    total, pages = history
    end = total if before is None else before
    if type(end) is not int or not 0 <= end <= total:
        raise ValueError("Invalid history offset.")
    start = max(0, end-limit)
    entries = []
    try:
        _check(stream, entry)
        with _window(budget) as capacity:
            pos = bisect_right(pages, start, key=lambda p: p.first) - 1
            while pos >= 0 and pos < len(pages) and pages[pos].first < end:
                page = pages[pos]
                stream.seek(page.start)
                source = _Bounded(stream, page.size)
                reader = _Reader(source, capacity)
                for offset in range(page.first, page.first+page.count):
                    if offset > page.first:
                        reader.expect(',')
                    if start <= offset < end:
                        item = _summary(reader, page.base, offset, page.linked)
                        if project_id is None or item["revision"].project_id == project_id:
                            entries.append(item)
                    else:
                        _row(reader)
                if reader.finish() != page.digest or source.left:
                    raise ValueError("History page checksum mismatch.")
                pos += 1
        _check(stream, entry)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise JournalInvalid("Invalid portable history page.") from exc
    return dict(entries=tuple(entries), scanned=end-start, next_before=start or None,
                commands=total, file_id=entry.index.file_id)
