"""Resume a verified set into a private, content-addressed staging directory."""
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextvars import Context
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event

from ..resources import Resources, ResourceGroup
from .. import platform_storage
from ..transport import FileResolver
from ..transport.chunks import ChunkStore
from ..transport.disk import _task_io
from ..transport.http_range import fetch
from .planning import UpdateConflict


@dataclass(frozen=True, slots=True)
class Delivery:
    component: str
    logical_bytes: int
    supplied_bytes: int
    reused_bytes: int


def _exists(store, ref):
    try:
        store.verify(ref)
    except FileNotFoundError:
        return False
    return True


def _assemble(store, item, source, ctx, buffer, base):
    """Stream plain files or decode signed blocks. Only publish the final verified identity."""
    digest = sha256()
    supplied = reused = 0
    with NamedTemporaryFile(dir=store.directory, delete=False) as out:
        path = Path(out.name)
    try:
        with path.open("wb") as out:
            def write(data):
                ctx.checkpoint()
                if out.write(data) != len(data):
                    raise OSError("Incomplete artifact.")
                digest.update(data)

            if item.chunks is None:
                with (source / item.release.digest.sha256).open("rb") as stream, ctx.reserve_memory(buffer):
                    while supplied < item.size:
                        data = stream.read(min(buffer, item.size - supplied))
                        if not data:
                            raise ValueError("Truncated artifact.")
                        write(data)
                        supplied += len(data)
                        del data
                    if stream.read(1):
                        raise ValueError("Oversized artifact.")
            else:
                # The verified base is immutable under the installation and collection locks.
                offsets = {}
                if item.base is not None:
                    if base is None or base.release != item.base or base.chunks is None:
                        raise UpdateConflict("wrong_base", item.name)
                    store.verify(base.ref)
                    offset = 0
                    for block in base.chunks.blocks:
                        offsets[block.logical] = offset
                        offset += block.logical.size
                chunks = ChunkStore(source, max_block=buffer, max_total=item.size)
                for index, block in enumerate(item.chunks.blocks):
                    ctx.checkpoint()
                    with ctx.reserve_memory(block.read_buffer_bytes):
                        if block.logical in offsets:
                            with (store.directory / base.release.digest.sha256).open("rb") as stream:
                                stream.seek(offsets[block.logical])
                                data = stream.read(block.logical.size)
                            if len(data) != block.logical.size or sha256(data).hexdigest() != block.logical.fingerprint.sha256:
                                raise ValueError("Damaged base block.")
                            reused += len(data)
                        else:
                            data = chunks.read_block(item.chunks, index)
                            supplied += block.stored.size
                        write(data)
                        del data
            if out.tell() != item.size or digest.hexdigest() != item.release.digest.sha256:
                raise ValueError("Final release identity mismatch.")
            platform_storage.sync_file(out)
        ctx.checkpoint()
        platform_storage.replace(path, store.directory / item.release.digest.sha256)
    finally:
        path.unlink(missing_ok=True)
    return Delivery(item.name, item.size, supplied, reused)


def deliver(root, store, policy, plan, group, *, bundle=None, urls=None, parallel=1,
            buffer=65536, progress=None, cancelled=None):
    if (type(group) is not ResourceGroup or type(parallel) is not int or not 1 <= parallel <= group.limits.slots
            or type(buffer) is not int or buffer < 1 or (bundle is None) == (urls is None)):
        raise ValueError("Expected bounded workers, a buffer and exactly one source.")
    if any(fn is not None and not callable(fn) for fn in (progress, cancelled)):
        raise TypeError("Invalid progress or cancellation callback.")
    network = urls is not None
    if network and policy.egress is None:
        raise PermissionError("Network disabled.")
    if not network:
        bundle = Path(bundle)
        if not bundle.is_dir():
            raise FileNotFoundError(bundle)
    else:
        urls = dict(urls)
    stop = Event()

    def stopped():
        return stop.is_set() or (cancelled is not None and cancelled())

    previous = {a.name: a for a in plan.current.artifacts}
    jobs = {}
    ready = {}
    physical = 0
    for item in plan.target:
        if stopped():
            raise CancelledError()
        if not network and item.base is not None and item not in plan.current.artifacts:
            base = previous.get(item.name)
            if base is None or base.release != item.base or base.chunks is None:
                raise UpdateConflict("wrong_base", item.name)
        if (store.directory / item.release.digest.sha256).exists() and group.run(
                lambda ctx: _exists(store, item.ref), request=Resources(1, min(item.size + 1, buffer,
                                                                               group.limits.memory_bytes)),
                cancelled=stopped):
            ready[item.ref] = Delivery(item.name, item.size, 0, item.size)
            continue
        if item.ref in jobs:
            continue
        memory = min(item.size, buffer) + 2
        if network:
            policy.egress.require(urls[item.ref])
            if item.size > policy.egress.max_download_bytes:
                raise UpdateConflict("download_limit", item.name)
        elif item.chunks is not None:
            if any(b.logical.size > buffer for b in item.chunks.blocks):
                raise UpdateConflict("block_limit", item.name)
            memory = max(b.read_buffer_bytes for b in item.chunks.blocks)
        physical += (sum(b.stored.size for b in item.chunks.blocks)
                     if item.chunks and not network else item.size)
        request = Resources(1, memory, item.size, 1, int(network), item.size if network else 0)
        if request.exceeds(group.limits) or physical > policy.max_bytes:
            raise UpdateConflict("delivery_limit", item.name)
        jobs[item.ref] = item, request

    def transfer(item, request):
        def work(ctx):
            if network:
                fetch(urls[item.ref], item.ref, store, root / "resume.sqlite", chunk_size=buffer,
                      timeout=policy.timeout, policy=policy.egress)
                with (store.directory / item.release.digest.sha256).open("r+b") as output:
                    platform_storage.sync_file(output)
                return Delivery(item.name, item.size, _task_io.get().transfers.usage().received_bytes, 0)
            return _assemble(store, item, bundle, ctx, min(item.size, buffer), previous.get(item.name))

        return group.run(work, request=request, cancelled=stopped, workload="background")

    # Bound simultaneous requests in every dimension before starting a wave.
    pending = list(jobs.values())
    count = len(ready) + len(jobs)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        while pending:
            batch = []
            total = Resources()
            width = parallel
            shared = group.machine.refresh() if group.machine is not None and parallel > 1 else None
            if shared is not None:
                # The actual grant is still authoritative. A full machine must
                # surface ResourceBusy rather than spinning on an empty batch.
                width = min(width, max(1, shared.slot_limit - shared.used.slots))
            while pending and len(batch) < width:
                proposed = total._change(pending[-1][1], 1)
                if proposed.exceeds(group.limits):
                    break
                if (batch and shared is not None and
                        shared.used.memory_bytes + proposed.memory_bytes > group.machine.limits.memory_bytes):
                    break
                total = proposed
                batch.append(pending.pop())
            futures = {pool.submit(Context().run, transfer, item, request): item for item, request in batch}
            try:
                for future in as_completed(futures):
                    result = future.result()
                    ready[futures[future].ref] = result
                    if progress:
                        progress(result, len(ready), count)
                    if stopped():
                        raise CancelledError()
            except BaseException:
                stop.set()
                raise
    platform_storage.sync_directory(store.directory)
    if stopped():
        raise CancelledError()
    return tuple(ready[a.ref] if ready[a.ref].component == a.name else Delivery(a.name, a.size, 0, a.size)
                 for a in plan.target)
