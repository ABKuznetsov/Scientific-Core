"""One private command per block. Run this client with an installed Scientific Core wheel."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from scientific_core.resources import Resources, ResourceHost
from scientific_core.sdk import Application


# This stdlib-only worker must be the direct child, not a venv launcher.
# Reserve the three helpers observed with -IBS on Windows x64 (3.11–3.15). This is
# an explicit cost of the sample executable, never a Core-wide allowance.
PYTHON = (getattr(sys, "_base_executable", None) or sys.executable) if sys.platform == "win32" else sys.executable
HELPERS = 3 if sys.platform == "win32" else 0


# An independent executable would read its own input format. The sleep here
# keeps the native threads visible to a sampler even on a very fast machine.
WORKER = """
import os, sys, threading, time
first, stop, work_slots = map(int, sys.argv[1:])
width = min(work_slots, int(os.environ['OMP_NUM_THREADS']))
output = [None] * (stop - first)
def fill(offset):
    for i in range(first + offset, stop, width):
        output[i - first] = i * i
    time.sleep(.12)
threads = [threading.Thread(target=fill, args=(i,)) for i in range(1, width)]
for thread in threads:
    thread.start()
fill(0)
for thread in threads:
    thread.join()
print(*output)
"""


def squares(group, count, accept, *, slots=2, block_size=32, start=0, cancelled=None):
    """The host owns the temporary file and confirms only complete, validated spans."""
    with TemporaryDirectory() as work:
        path = Path(work) / "output"

        def compute(ctx, first, stop):
            with path.open("wb") as stream:
                return ctx.run_external([PYTHON, "-IBS", "-c", WORKER, str(first), str(stop),
                                         str(ctx.slots - HELPERS)],
                                        stdout=stream, sample_interval=.01)

        def transfer(ctx, first, stop, report):
            with ctx.reserve_memory(16384):
                values = tuple(map(int, path.read_bytes().split()))
            if len(values) != stop - first:
                raise ValueError("Incomplete external block.")
            return values

        return group.run_blocks(count, compute, accept, transfer=transfer, start=start,
                                request=Resources(slots + HELPERS, 32768), min_slots=1 + HELPERS, block_size=block_size,
                                timeout=10, admission_timeout=3, cancelled=cancelled)


def main():
    values = []
    with Application() as app:
        group = app.resources(ResourceHost(Resources(2 + HELPERS, 1 << 20), machine=None))
        report = squares(group, 65, lambda first, stop, block: values.extend(block))
        if values != [x * x for x in range(65)] or group.used != Resources():
            raise RuntimeError("Unexpected results or retained resources.")
        print(json.dumps(asdict(report), sort_keys=True))


if __name__ == "__main__":
    main()
