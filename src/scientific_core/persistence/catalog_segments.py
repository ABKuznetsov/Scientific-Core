"""Bounded, immutable parts of a working catalog. Portable exports always use v1."""
from dataclasses import replace
from hashlib import sha256
import re
from stat import S_ISREG
from struct import Struct

from ..data.grids import _check_grids
from ..project import ProjectConflict
from ..resources.storage import _admit
from ..transport.chunks import ChunkResolver
from ..transport.disk import _checkpoint
from .catalog_io import (Header, _MAGIC, _MAX_INDEX, _PREFIX, check_limit, index_reader,
                         read_manifests)
from .journal import JournalInvalid
from .storage import _staging, _write_atomic


MAGIC = b"SCSEG002"
MAX_PARTS = 32
_ENTRY = Struct(">32sQ")
_NAME = re.compile(r"sc-catalog-([a-f0-9]{64})\.part")


def obsolete(name, index):
    match = _NAME.fullmatch(name)
    return bool(match and index is not None and
                all(match[1] != digest.hex() for digest, _ in index.parts))


def _marker(parts):
    body = b"".join(_ENTRY.pack(*p) for p in parts)
    return _PREFIX.pack(MAGIC, len(body), sha256(body).digest()) + body


def size(parts):
    return _PREFIX.size + len(parts) * _ENTRY.size + sum(n for _, n in parts)


def can_extend(index, header, limit):
    total = index.start + _ENTRY.size + header.size
    return (len(index.parts) < MAX_PARTS and total <= _MAX_INDEX + _PREFIX.size
            and (limit is None or total <= limit))


def _path(root, digest):
    return root / ("sc-catalog-" + digest.hex() + ".part")


def _read_marker(stream, limit):
    prefix = stream.read(_PREFIX.size)
    if len(prefix) != _PREFIX.size:
        raise JournalInvalid("Truncated catalog marker.")
    magic, length, digest = _PREFIX.unpack(prefix)
    if (magic != MAGIC or not 0 < length <= MAX_PARTS * _ENTRY.size or length % _ENTRY.size):
        raise JournalInvalid("Invalid catalog marker.")
    check_limit(limit, _PREFIX.size + length)
    body = stream.read(length)
    if len(body) != length or stream.read(1) or sha256(body).digest() != digest:
        raise JournalInvalid("Invalid catalog marker checksum.")
    parts = tuple(_ENTRY.iter_unpack(body))
    if (len({key for key, _ in parts}) != len(parts) or any(n <= _PREFIX.size for _, n in parts)
            or size(parts) > _MAX_INDEX + _PREFIX.size):
        raise JournalInvalid("Invalid catalog segment list.")
    check_limit(limit, size(parts))
    return digest.hex(), parts


def _checked_path(root, key, length):
    path = _path(root, key)
    try:
        stat = path.lstat()
    except FileNotFoundError as exc:
        raise JournalInvalid("Missing catalog segment.") from exc
    if not S_ISREG(stat.st_mode) or stat.st_size != length:
        raise JournalInvalid("Missing or invalid catalog segment.")
    return path


def check(root, stream, index, verify):
    from .project_file import _copy
    if stream.read(_PREFIX.size + MAX_PARTS * _ENTRY.size + 1) != _marker(index.parts):
        raise ProjectConflict("Reopen the changed catalog.")
    for key, length in index.parts:
        path = _checked_path(root, key, length)
        if verify:
            with path.open("rb", buffering=0) as part:
                payload = length - _PREFIX.size
                if part.read(_PREFIX.size) != _PREFIX.pack(_MAGIC, payload, key):
                    raise JournalInvalid("Catalog segment identity changed.")
                digest = sha256()
                _copy(part, payload, digest=digest)
                if digest.digest() != key or part.read(1):
                    raise JournalInvalid("Invalid catalog segment checksum.")


def load(root, stream, store, limit):
    from .project_file import _read_index, _source, _declaration
    marker, parts = _read_marker(stream, limit)
    with _checked_path(root, *parts[0]).open("rb", buffering=0) as base:
        index = _read_index(base, store, limit)
        if base.read(1) or index.file_id != parts[0][0].hex():
            raise JournalInvalid("Wrong base catalog.")
    if len(parts) == 1:
        return replace(index, parts=parts, file_id=marker, start=size(parts))
    manifests = list(index.manifests)
    blocks = {b.stored.fingerprint.sha256: b for m in manifests for b in m.blocks}
    catalog = index.catalog
    objects = {m.logical.fingerprint.sha256: m.logical for m in manifests}
    try:
        for key, length in parts[1:]:
            _checkpoint()
            path = _checked_path(root, key, length)
            with path.open("rb", buffering=0) as part, index_reader(part, limit) as (reader, identity, actual):
                if key.hex() != identity or length != actual:
                    raise JournalInvalid("Wrong catalog segment.")
                reader.expect("[null,")
                additions = tuple(read_manifests(reader, store, blocks))
                owner = ChunkResolver(store, additions)
                for item in additions:
                    token = item.logical.fingerprint.sha256
                    if token in objects:
                        raise JournalInvalid("Repeated catalog content.")
                    objects[token] = item.logical
                    catalog._locations[item.logical] = owner
                manifests.extend(additions)
                reader.expect(",")
                sources = []
                for row in reader.rows():
                    source = _source(row, catalog._locations[objects[row[1]]], objects)
                    if source.ref in catalog._sources:
                        raise JournalInvalid("Repeated array declaration.")
                    catalog.add(source)
                    sources.append(source)
                reader.expect("]")
            canonical = Header(None, (), additions, sources, _declaration)
            if canonical.size != length or canonical.digest != key or not (additions or sources):
                raise JournalInvalid("Noncanonical catalog segment.")
        _check_grids(catalog._sources.values())
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, RecursionError, OverflowError) as exc:
        raise JournalInvalid("Malformed segmented catalog.") from exc
    return replace(index, parts=parts, file_id=marker, start=size(parts),
                   blocks=tuple(b.stored for b in blocks.values()),
                   manifests=tuple(manifests), declarations=len(catalog._sources))


def publish(journal, header, updated, target, budget, append):
    """Flush a new immutable part before switching the only catalog marker."""
    parts = journal._embedded.parts if append else ()
    parts += ((header.digest, header.size),)
    total = size(parts)
    if len(parts) > MAX_PARTS or total > _MAX_INDEX + _PREFIX.size:
        raise ValueError("Segmented catalog exceeds the format limit.")
    check_limit(journal._catalog_limit, total)
    marker = _marker(parts)
    result = replace(updated, parts=parts, start=total, file_id=_PREFIX.unpack_from(marker)[2].hex())
    path = _path(journal._root, header.digest)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise JournalInvalid("Invalid catalog segment target.")
    charge = header.size + len(marker)
    with _admit(budget, journal._root, charge):
        with _staging(path, True, buffering=0, publish=journal._publish) as out:
            header.write(out)
            header.verify_stage(out)
        _checkpoint()
        _write_atomic(target, marker, sync_directory=True, verify=True, publish=journal._publish)
    return result, charge
