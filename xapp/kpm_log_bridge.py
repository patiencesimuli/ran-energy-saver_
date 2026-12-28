#!/usr/bin/env python3
"""Feed FlexRIC's KPM monitor output into the sleep loop, without touching FlexRIC's code.

The KPM monitor xApp prints the measurements it receives. This script reads those lines,
picks out PRB use, and passes it to SleepLoop (xapp/kpm_adapter.py).

On the VM, with the near-RT RIC, gNB and UE running, and the forecast service up:
    ./build/examples/xApp/c/monitor/xapp_kpm_moni | python xapp/kpm_log_bridge.py --square 5077
(The path to the KPM monitor depends on your FlexRIC version; look under build/examples/xApp/.)
Add --echo to also print FlexRIC's own lines.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kpm_adapter import SleepLoop  # noqa: E402

# measurement name, then anything that isn't a digit, then a number
PATTERNS = {
    "used": re.compile(r"(RRU\.PrbUsedDl|RRU\.PrbTotDl)\D*?([-+]?\d+(?:\.\d+)?)"),
    "avail": re.compile(r"(RRU\.PrbAvailDl)\D*?([-+]?\d+(?:\.\d+)?)"),
    "cell": re.compile(r"(?:cell|nr_cellid|NRCellID|cell_id)\D*?(\d+)", re.I),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--square", type=int, required=True, help="Milan square whose traffic to replay")
    ap.add_argument("--bucket", type=float, default=60.0, help="seconds of KPM reports per simulated hour")
    ap.add_argument("--data", default=None, help="data folder (default: from config.yaml)")
    ap.add_argument("--echo", action="store_true")
    args = ap.parse_args()

    loop = SleepLoop(args.url, args.square, data_dir=args.data, bucket_s=args.bucket)
    avail, cell, seen = None, "1", 0
    for line in sys.stdin:
        if args.echo:
            print(line, end="")
        if m := PATTERNS["cell"].search(line):
            cell = m.group(1)
        if m := PATTERNS["avail"].search(line):
            avail = float(m.group(2))
        if m := PATTERNS["used"].search(line):
            seen += 1
            value = float(m.group(2))
            # RRU.PrbTotDl is already a percentage; RRU.PrbUsedDl needs the available PRBs
            loop.on_kpm(cell, value, avail if m.group(1) == "RRU.PrbUsedDl" else None)
    if not seen:
        print("No PRB measurements found in the input. Run with --echo to see what the KPM monitor prints, "
              "then adjust PATTERNS at the top of this file.", file=sys.stderr)


if __name__ == "__main__":
    main()
