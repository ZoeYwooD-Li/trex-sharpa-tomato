"""Relay training output and time the steady-state window of the AB311 smoke."""
import math
import os
import re
import sys
import time

warmup_batches = int(os.environ["SMOKE_WARMUP_BATCHES"])
total_batches = int(os.environ["MAX_TRAIN_BATCHES"])
last_step = total_batches - 1
val_pattern = re.compile(rb"\[Val step=%d\] act=(\S+) tac=(\S+)" % last_step)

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
        val = val_pattern.search(rec)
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
        if int(step[1]) == warmup_batches - 1 and started is None:
            started = now
        if int(step[1]) == last_step and started is not None and duration is None:
            duration = now - started
if not validated:
    sys.exit(f"Missing finite validation at microbatch {total_batches}; inspect run.log")
if not duration or duration <= 0:
    sys.exit("Missing timed steps in smoke log; inspect run.log")
examples = (total_batches - warmup_batches) * int(os.environ["NUM_PROCESSES"]) * int(os.environ["TRAIN_BSZ"])
print(f"\nMEASURED samples/s={examples/duration:.2f} ({examples} examples in {duration:.3f}s)")
