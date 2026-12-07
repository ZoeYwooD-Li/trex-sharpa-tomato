"""Relay training output and time microbatches 5–20 of the AB311 smoke."""
import math
import os
import re
import sys
import time

buffer = b""
started = None
duration = None
validated = False
while True:
    part = sys.stdin.buffer.read1(16384)
    if not part:
        break
    now = time.monotonic()
    sys.stdout.buffer.write(part)
    records = re.split(br"[\r\n]", buffer + part)
    buffer = records.pop()
    for rec in records:
        val = re.search(br"\[Val step=19\] act=(\S+) tac=(\S+)", rec)
        if val:
            if not all(math.isfinite(float(x)) for x in val.groups()):
                raise ValueError("Nonfinite validation loss")
            validated = True
        step = re.search(br"\bstep=(\d+)\b", rec)
        if step is None or b"opt=" not in rec:
            continue
        loss = re.search(br"\bloss=([^,\] ]+)", rec)
        if loss is None or not math.isfinite(float(loss[1])):
            raise ValueError("Missing or nonfinite training loss")
        if int(step[1]) == 3 and started is None:
            started = now
        if int(step[1]) == 19 and started is not None and duration is None:
            duration = now - started
if not validated:
    sys.exit("Missing finite validation at microbatch 20; inspect run.log")
if not duration or duration <= 0:
    sys.exit("Missing timed steps in smoke log; inspect run.log")
n = 16 * int(os.environ["NUM_PROCESSES"]) * int(os.environ["TRAIN_BSZ"])
print(f"\nMEASURED samples/s={n/duration:.2f} ({n} examples in {duration:.3f}s)")
