"""Local byte storage independent of the snapshot codec."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from .. import platform_storage
from ..project import ProjectConflict


class CheckpointConflict(ProjectConflict):
    """The destination no longer matches the bytes observed by this session."""

    def __init__(self, path, reason, expected):
        self.path = path
        self.reason = reason
        self.expected = expected
        super().__init__(f"Checkpoint {reason}. Reopen or save to a new path.")


def _destination(path):
    # Normalize parent aliases, without following a link in the final component.
    path = Path(path)
    return path.parent.resolve() / path.name


class DirectorySyncError(OSError):
    """Replacement completed, but directory durability could not be confirmed."""


def write_atomic(path, data: bytes, *, sync_directory=False) -> None:
    _write_atomic(path, data, sync_directory=sync_directory)


def _write_atomic(path, data: bytes, *, sync_directory=False, verify=False, publish=None) -> int:
    with _staging(path, sync_directory, publish=publish) as stream:
        written = stream.write(data)
        if written != len(data):
            raise OSError("Incomplete checkpoint write.")
        platform_storage.sync_file(stream)
        if verify:
            # Only small commit markers use this path. Check before replacing the old marker.
            stream.seek(0)
            if stream.read(len(data) + 1) != data:
                raise OSError("Staged commit marker failed readback.")
    return written


@contextmanager
def _staging(path, sync_directory, *, buffering=-1, publish=None):
    """The producer must sync and validate before returning control for replacement."""
    target = Path(path)
    profile = platform_storage.capabilities()
    if sync_directory and not (profile.directory_sync or profile.write_through_replace):
        raise NotImplementedError("Durable replacement unavailable.")
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=".sc-tmp-", delete=False, buffering=buffering) as stream:
            temporary = Path(stream.name)
            yield stream
        if publish is None:
            platform_storage.replace(temporary, target)
        else:
            publish(temporary, target)
        temporary = None
        if sync_directory and profile.directory_sync:
            try:
                platform_storage.sync_directory(target.parent)
            except OSError as error:
                raise DirectorySyncError(error.errno, "File replaced; parent directory sync failed.", target) from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read(path) -> bytes:
    return Path(path).read_bytes()
