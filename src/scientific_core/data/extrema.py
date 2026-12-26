"""Disposable native numeric trees. Only the owner holds the trusted index manifest."""
from array import array
from hashlib import sha256
from struct import pack
import sys

from .series import NumericColumn, _BLOCK, _NumericTree, _allocate, _check
from ..transport.cache import CachePolicy
from ..transport.memory import _hold_payload


def _layout(series, name, positive):
    if type(positive) is not bool:
        raise TypeError("Expected a boolean display option.")
    row = series.values(name)
    if type(row) is not NumericColumn or row._identity is None:
        raise TypeError("Use a compact or sealed numeric column.")
    digest = sha256(sys.byteorder.encode() + row._format.encode())
    digest.update(pack(">QIBB?", len(row), _BLOCK, array("q").itemsize, row._width, positive))
    row._identity(digest)
    indexed = []
    for i, run in enumerate(series._channel_runs(name, positive)):
        if i % 256 == 0:
            _check()
        digest.update(pack(">QQ", run.start, run.stop))
        if run.stop - run.start > 2 * _BLOCK:
            indexed.append(run)
    return b"SCEX\x01" + digest.digest(), row, indexed


def save(series, name, store, positive):
    header, row, runs = _layout(series, name, positive)
    if store.max_block < len(header):
        raise ValueError("Block limit too small for an extrema index.")
    series.prepare_extrema(channels=(name,), positive_only=positive)
    step = min(1024**2, store.max_block)

    def blocks():
        yield header
        for run in runs:
            for field in (run.tree._indices, run.tree._values):
                with memoryview(field).cast("B") as raw:
                    for offset in range(0, len(raw), step):
                        _check()
                        with _hold_payload(store._budget, min(step, len(raw) - offset)):
                            yield bytes(raw[offset:offset + step])

    manifest = store.write(blocks())
    series._open()
    return manifest


def restore(series, name, store, manifest, positive):
    header, row, runs = _layout(series, name, positive)
    store._validate(manifest)
    needed = sum(run.tree_bytes(row) for run in runs)
    if manifest.logical.size != len(header) + needed:
        raise ValueError("Unexpected extrema index length.")
    blocks = store.iter_blocks(manifest, policy=CachePolicy.BYPASS)
    if next(blocks, None) != header:
        raise ValueError("Incompatible extrema index or source.")
    replaced = sum(run.tree_bytes(row) for run in runs if run.tree is not None and run.lease is None)
    pending = []
    with _allocate(series._reservation, needed, replaced):
        for run in runs:
            tree = _NumericTree(2 * ((run.stop - run.start) // _BLOCK), row._format)
            for field in (tree._indices, tree._values):
                with memoryview(field).cast("B") as raw:
                    offset = 0
                    while offset < len(raw):
                        part = next(blocks, None)
                        if part is None or offset + len(part) > len(raw):
                            raise ValueError("Invalid extrema buffer boundary.")
                        raw[offset:offset + len(part)] = part
                        offset += len(part)
                        del part
            pending.append(tree)
        # Exhaust the iterator to check the whole digest, including the final block.
        if next(blocks, None) is not None:
            raise ValueError("Trailing extrema data.")
        _check()
        series._open()
        for run, tree in zip(runs, pending):
            run.release_index()
            run.tree = tree
