"""Durable source registration and bounded replay into the shared stream scheduler."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from sys import byteorder
from threading import Lock
from types import MappingProxyType

from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..resources import Resources, ResourceBusy
from ..resources.recording_queues import _RecordingLane
from ..runtime.diagnostics import _phase
from .fifo import SampleBatch, _breaks
from .record_log import _Log, RecordingCorrupt, StreamLoss
from .record_ingress import _Ingress, _packet_limits
from .record_compression import CompressionStatus, _Compression
from .record_segments import HEAD, RESUME_SCRATCH, SCRATCH, RecordingStorage, _Segments
from .scheduling import StreamLoad
from .series import UniformAxis, _check
from .streams import StreamConflict, _position


@dataclass(frozen=True, slots=True)
class RecordingStatus:
    """Registered is the durable source cursor. Archived includes explicitly resolved losses."""
    registered: int
    archived: int
    unconfirmed_stop: int | None
    archive_attempts: int
    connected: bool
    packets: int
    stored_bytes: int
    lost_samples: int
    loss_count: int
    scheduled: StreamLoad
    idle: bool
    complete: bool


class StreamRecording:
    """A dedicated local archive and its recoverable, volatile view. Use group.recording()."""

    def __init__(self, group, directory, stream_id, channels, capacity, *, create, commit, sink_id,
                 max_bytes, archive_samples, archive_request, segment_bytes, compression,
                 recovery, reserve_bytes, compression_packets, max_pending_samples, max_pending_segments,
                 adaptive_backlog=False, ingress_packets=0, max_ingress_packets=None,
                 source_packets=0, min_source_packets=None, max_source_packets=None, **layout):
        _check_identifier(stream_id, "Stream ID")
        ingress_packets, max_ingress_packets = _packet_limits(ingress_packets, None, max_ingress_packets)
        automatic_minimum = min_source_packets is None
        if type(min_source_packets) is str and min_source_packets == "auto":
            automatic_minimum = True
            min_source_packets = 1  # validated below, including the requirement for automatic depth
        source_packets, max_source_packets = _packet_limits(source_packets, min_source_packets, max_source_packets)
        if source_packets and not ingress_packets:
            raise ValueError("Source buffering requires an enabled ingress queue.")
        self._ingress = None
        if type(adaptive_backlog) is not bool:
            raise ValueError("Expected an explicit adaptive backlog flag.")
        if type(create) is not bool or type(max_bytes) is not int or not 1 <= max_bytes < 2**63:
            raise ValueError("Expected an explicit creation policy and a positive recording byte limit.")
        if commit is not None:
            _check_identifier(sink_id, "Sink ID")
            if not callable(commit):
                raise TypeError("Expected an archive callback.")
        elif sink_id is not None:
            raise ValueError("A sink ID requires an external callback.")
        if (segment_bytes is not None and
                (type(segment_bytes) is not int or not 1 <= segment_bytes < 2**63)):
            raise ValueError("Expected a positive segment byte target.")
        if compression not in ("raw", "auto", "adaptive") or recovery not in ("full", "checkpoint"):
            raise ValueError("Unknown compression or recovery mode.")
        budget = group.storage_budget
        if (type(reserve_bytes) is not int or reserve_bytes < 0
                or reserve_bytes and budget is None):
            raise ValueError("Recording headroom requires a persistent storage budget.")
        root = Path(directory)
        if not create and (root / HEAD).exists() and (root / "recording.sqlite3").exists():
            raise RecordingCorrupt("Ambiguous recording format.")
        adaptive = compression == "adaptive"
        if max_pending_segments is not None and (not adaptive or type(max_pending_segments) is not int
                                                  or max_pending_segments < 1):
            raise ValueError("A positive segment queue limit requires adaptive compression.")
        if type(compression_packets) is not int or not 1 <= compression_packets <= 4096:
            raise ValueError("Expected 1 to 4096 packet operations per compression slice.")
        segmented = ((segment_bytes is not None or budget is not None or adaptive) if create
                     else (root / HEAD).exists())
        if not segmented and (budget is not None or segment_bytes is not None or
                              recovery != "full" or compression != "auto"):
            raise ValueError("Storage budgeting, codecs and checkpoints require segmented recording.")
        self._producer = Lock()
        self._group = group.child()
        try:
            ring = self._ring = self._group.streaming_buffer(channels, capacity,
                                                            require_archive=True, **layout)
            if not ring._history:
                raise ValueError("A recording requires retained pages.")
            if max_pending_samples is not None and (type(max_pending_samples) is not int
                                                     or max_pending_samples < ring._batch):
                raise ValueError("The archive queue limit must fit a full packet.")
            with self._group._scope._guard():
                lane = _RecordingLane(group._host._recordings, max_pending_samples,
                                      max_pending_segments, ring._batch, adaptive_backlog)
                self._lane = self._group._scope.own(lane)
            clock = ring._clock
            profile = dict(version=1, source=stream_id, sink=sink_id, channels=channels,
                           format=ring._fmt, byteorder=byteorder, start=clock.start,
                           step=clock.step, max_batch=ring._batch)
            self._width = ring._stride//ring._size
            stride = self._width*len(channels)
            largest = stride*ring._batch + (ring._batch+7)//8
            # Concurrent producer packing, verified input and recovery scratch.
            # The scheduler accounts separately for its one decoded input packet.
            scratch = 6*largest + SCRATCH if segmented else 4*largest
            if adaptive:
                scratch += RESUME_SCRATCH
            # Charge the maximum payload with break mask for every slot.
            ingress_bytes = (ingress_packets + source_packets)*largest
            fixed = Resources(memory_bytes=scratch + ingress_bytes, files=3)
            reservation = self._group.reserve(fixed)

            def schedule():
                scheduler = ring.scheduler(lambda batch:self._log.deliver(batch, commit),
                                           pending_packets=1, archive_samples=archive_samples,
                                           archive_request=archive_request)
                scheduler._include_fixed(fixed)
                scheduler._lane = self._lane
                return scheduler

            # Validate the entire admission profile before creating a new file.
            if create:
                self._scheduler = schedule()
            common = dict(create=create, limit=max_bytes, width=stride, batch=ring._batch, lane=self._lane)
            if segmented:
                log = _Segments(root, profile, **common, segment_bytes=segment_bytes,
                                compression="raw" if adaptive else compression, recovery=recovery, budget=budget,
                                reserve_bytes=reserve_bytes)
            else:
                log = _Log(root, profile, **common)
            try:
                self._log = self._group._scope.own(log)
            except BaseException:
                log.close()
                raise
            if not create:
                with _phase("recording_recover"):
                    self._restore()
                self._scheduler = schedule()
            if commit is None and archive_samples is None and group.machine is not None:
                self._scheduler._local_log = self._log
            if adaptive:
                self._scheduler._compression = _Compression(log, self._group, self._producer,
                                                            largest, compression_packets)
            log._update_queue()
            if log.state.pending is not None:
                # The external side effect might already have happened. The
                # owner must verify it or explicitly request idempotent retry.
                self._scheduler._paused.add("archive")
            if ingress_packets:
                self._ingress = _Ingress(self, reservation, largest, ingress_packets, max_ingress_packets,
                                         source_packets, max_source_packets, automatic_minimum)
        except BaseException:
            self._group.close()
            raise

    @property
    def ring(self):
        """Read leases, windows and incremental chains. The scheduler owns publication."""
        return self._ring

    def _open(self):
        if self._group._stopped:
            raise ScopeClosed("Recording closed.")
        self._log._open()

    def _decode(self, row, first, stop):
        a, b, reason, raw = row
        if reason is not None or not a <= first < stop <= b:
            raise RecordingCorrupt("Missing or invalid data interval.")
        stride = (b-a)*self._width
        start = (first-a)*self._width
        end = (stop-a)*self._width
        channels = {k:raw[j*stride+start:j*stride+end] for j,k in enumerate(self._ring._names)}
        breaks = _breaks(raw, (b-a+7)//8, a, first, stop)
        return channels, tuple(i-first for i in breaks)

    def _load(self, first, stop):
        with _phase("recording_read"):
            return self._decode(self._log.data(first), first, stop)

    def _restore(self):
        # The selected verification has completed. Build a private FIFO before
        # giving the caller any access, including when a delivery split a packet.
        ring, log = self._ring, self._log
        state = log.state
        stop = min(state.registered, state.archived+ring._capacity)
        gaps = log.losses(state.archived, 1)
        if gaps:
            stop = min(stop, gaps[0].first)
        first = max(log.last_loss(stop), stop-ring._capacity)
        ring._floor = ring._stop = ring._archived = first
        while first < stop:
            _check()
            row = log.data(first)
            end = min(row[1], stop)
            channels, breaks = self._decode(row, first, end)
            first = ring.append(channels, first=first, breaks=breaks)
            ring._archived = min(first, state.archived)
        ring._archive_end = state.pending

    def _pack(self, channels, first, breaks):
        data, end = self._ring._packet(channels, first, breaks)
        mask = bytearray((end-first+7)//8)
        for i in breaks:
            mask[i//8] |= 1 << (i%8)
        return end, b"".join((*data, mask))

    @contextmanager
    def _writing_packet(self):
        if not self._producer.acquire(blocking=False):
            raise ResourceBusy("recording_writer")
        try:
            with _phase("recording_register"):
                yield
        finally:
            self._producer.release()

    def _write_packed(self, first, end, payload, *, write_timeout, following=()):
        with self._writing_packet():
            return self._append(first, end, payload, write_timeout, following)

    def _append(self, first, end, payload, write_timeout, following=()):
        observation = None
        if self._lane.window is not None:
            # Read only cached UARM state, outside the journal and queue locks.
            observation = self._lane.observe(end-first, self._scheduler._archive_signal())
        return self._log.append(first, end, None, payload, write_timeout=write_timeout,
                                observation=observation, following=following)

    def _direct(self):
        return self._ingress.writing(direct=True) if self._ingress else nullcontext()

    def _input(self):
        if not self._ingress:
            raise ValueError("Enable ingress_packets when opening the recording.")
        return self._ingress

    def enqueue(self, channels, *, first, breaks=()):
        """Copy to bounded RAM. Retain the source until wait_registered confirms the stop."""
        self._open()
        _position(first)
        return self._input().enqueue(channels, first, breaks)

    def capture(self, channels, *, first, breaks=()):
        """Copy at the source. Owner poll transfers packets. Keep replayable input until registered."""
        self._open()
        _position(first)
        return self._input().enqueue(channels, first, breaks, capture=True)

    def ingress_status(self):
        """Report submitted and confirmed stops independently, including after a write failure."""
        return self._input().status()

    def wait_registered(self, stop, timeout):
        """Wait for a local durable prefix. False means timeout. Does not advance the archive."""
        return self._input().wait(stop, timeout)

    def retry_ingress(self):
        """Retry the retained head after correcting a storage failure with known outcome."""
        self._input().retry()

    def offer(self, channels, *, first, breaks=(), write_timeout=None):
        """Register one packet. write_timeout bounds admission, never an in-flight commit."""
        self._open()
        _position(first)
        with self._direct(), self._writing_packet():
            end, payload = self._pack(channels, first, breaks)
            return self._append(first, end, payload, write_timeout)

    def disconnect(self):
        """Persist interruption and return the first missing absolute position."""
        self._open()
        with self._direct():
            return self._log.connect(False)

    def reconnect(self, first):
        """Resume at the persisted cursor, refusing silent skips."""
        self._open()
        _position(first)
        with self._direct():
            return self._log.connect(True, first)

    def record_loss(self, first, stop, *, reason, write_timeout=None):
        """Declare an irrecoverable interval explicitly. No synthetic values are generated."""
        self._open()
        _position(first)
        _position(stop)
        _check_identifier(reason, "Loss reason")
        if first >= stop:
            raise ValueError("Expected a nonempty loss interval.")
        clock = self._ring._clock
        UniformAxis(stop, clock.start, clock.step)
        with self._direct(), _phase("recording_loss"):
            return self._log.append(first, stop, reason, b"", write_timeout=write_timeout)

    def losses(self, first=0, *, limit=256):
        """Return at most limit losses ending after first. Continue from the last stop."""
        self._open()
        _position(first)
        if type(limit) is not int or not 1 <= limit <= 65536:
            raise ValueError("Invalid loss page limit.")
        return self._log.losses(first, limit)

    def read(self, position):
        """Read the complete registered packet or loss containing this absolute position."""
        self._open()
        _position(position)
        with _phase("recording_read"):
            row = self._log.data(position)
        first, stop, reason, _ = row
        if reason is not None:
            return StreamLoss(first, stop, reason)
        data, offsets = self._decode(row, first, stop)
        clock = self._ring._clock
        axis = UniformAxis(stop-first, clock.start, clock.step, offset=first)
        return SampleBatch(first, stop, axis, self._ring._fmt, MappingProxyType(data),
                           tuple(first+i for i in offsets), ())

    def storage(self):
        """Report retained file sizes, compression, checkpoint and reserved disk headroom."""
        self._open()
        if isinstance(self._log, _Segments):
            return self._log.storage()
        with self._log._access() as state:
            size = (self._log._root / "recording.sqlite3").stat().st_size
            return RecordingStorage(1, None, 0, 0, 0, state.stored, state.stored, 0, size, 0,
                                    "full", self._log.checked_on_open)

    def checkpoint(self):
        """Seal the current segment. A second call without new input does no I/O."""
        self._open()
        if not isinstance(self._log, _Segments):
            raise ValueError("Only segmented recordings support explicit checkpoints.")
        return self._log.checkpoint()

    def compression_status(self):
        """Background progress and last UARM wait reason on the owner thread."""
        self._open()
        load = self._scheduler.usage()
        compression = self._scheduler._compression
        if compression is None:
            return CompressionStatus(False, False, False, 0, 0, 0, 0, None)
        return compression.status(load)

    def queue_status(self):
        """Current backlog, high water marks, backpressure and shared host admissions."""
        self._open()
        return self._lane.status()

    def wait_writable(self, timeout):
        """Wait up to timeout seconds for queue pressure to clear on a producer thread."""
        self._open()
        return self._lane.wait_writable(timeout)

    def pause_compression(self):
        """Stop after the current packet, retaining private progress and the original."""
        self._open()
        self._scheduler._open()
        compression = self._scheduler._compression
        if compression is None:
            raise ValueError("Enable adaptive compression first.")
        compression.paused = True
        compression.interrupt.set()

    def resume_compression(self):
        """Allow the next eligible background rewrite on poll."""
        self._open()
        self._scheduler._open()
        compression = self._scheduler._compression
        if compression is None:
            raise ValueError("Enable adaptive compression first.")
        compression.paused = False
        compression.until = 0

    def discard_compression_progress(self):
        """Drop a paused private copy, retaining the original and its pending work."""
        self._open()
        self._scheduler._open()
        compression = self._scheduler._compression
        if compression is None:
            raise ValueError("Enable adaptive compression first.")
        if not compression.paused or "compress" in self._scheduler._running:
            raise ResourceBusy("compress")
        return compression.discard()

    def usage(self):
        self._open()
        load = self._scheduler.usage()
        pending = self._ingress and self._ingress.has_pending()
        state = self._log.state
        caught_up = (not pending and load.stream.stop == state.registered == state.archived
                     and not load.stream.archive_backlog)
        idle = load.idle and caught_up
        complete = (caught_up and state.connected and not state.losses
                    and self._scheduler._foreground_idle())
        return RecordingStatus(state.registered, state.archived, state.pending, state.attempts,
                               state.connected,
                               state.packets, state.stored, state.lost, state.losses, load, idle,
                               complete)

    def _feed(self):
        schedule = self._scheduler
        first = schedule._accepted
        if schedule._packets or first >= self._log.state.registered:
            return
        interval = self._log.next_interval(first)
        if interval is None:
            return
        end, reason = interval
        if reason is None:
            schedule._enqueue_record(first, end, self._load)
            return
        # A discontinuity starts a fresh consecutive FIFO extent. Wait for old
        # readers and the last confirmed sample, without revoking any lease.
        ring = self._ring
        with ring._lock:
            if (schedule._running.keys()-{"compress"} or ring._readers or ring._archived != first
                    or self._log.state.archived < end):
                return
            ring._floor = ring._stop = ring._archived = schedule._accepted = end

    def poll(self, *, timing=None):
        """Service durable input, foreground work and optional archive maintenance."""
        self._open()
        self._scheduler._open()
        if self._ingress is not None:
            self._ingress.service()
        self._feed()
        return self._scheduler.poll(timing=timing)

    def request_plot(self, viewport, *, channels=None, memory_bytes=0, max_points=1_000_000):
        return self._scheduler.request_plot(viewport, channels=channels, memory_bytes=memory_bytes,
                                            max_points=max_points)

    def request_compute(self, work, *, request=None, min_slots=1):
        return self._scheduler.request_compute(work, request=request, min_slots=min_slots)

    def cancel(self, ticket):
        return self._scheduler.cancel(ticket)

    def retry(self, role):
        self._open()
        self._scheduler.retry(role)

    def confirm_archive(self, first, stop):
        """The trusted host verified the exact outstanding commit in its external sink."""
        self._open()
        self._scheduler._open()
        _position(first)
        _position(stop)
        if "archive" not in self._scheduler._paused or self._log.state.pending is None:
            raise StreamConflict("No uncertain archive delivery to confirm.")
        self._log.confirm(first, stop)
        with self._ring._lock:
            self._ring._archived = stop
            self._ring._archive_end = None
        self._scheduler.retry("archive")

    def close(self, *, discard_pending=False):
        """Refuse to drop volatile input unless explicitly discarded. Durable data remains."""
        if type(discard_pending) is not bool:
            raise ValueError("Expected an explicit discard flag.")
        if self._ingress:
            self._ingress.prepare_close(discard_pending)
        self._group.close()
