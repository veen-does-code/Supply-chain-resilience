"""Build data/chokepoint_daily.csv (and optionally a replay snapshot) from GDELT 1.0 daily exports.

Examples
--------
Use zips you already have:
    python scripts/build_history.py --input-dir path/to/zips

Download a date range from data.gdeltproject.org (about 5-7 MB per day):
    python scripts/build_history.py --download --start 2026-06-01 --end 2026-08-31

Also save one day's chokepoint events as the demo replay snapshot:
    python scripts/build_history.py --input-dir path/to/zips --replay-date 2026-08-18

New days are merged into the existing CSV, so the history can be extended
over time (more days -> better baselines and calibration).
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from history_builder import (  # noqa: E402
    DAILY_COLUMNS, chokepoint_events, daily_chokepoint_stats, day_from_filename, read_daily_export,
)

DATA = ROOT / "data"
DAILY_URL = "https://data.gdeltproject.org/events/{stamp}.export.CSV.zip"


def _download(start: str, end: str, target: Path) -> list[Path]:
    paths = []
    day, last = date.fromisoformat(start), date.fromisoformat(end)
    while day <= last:
        stamp = day.strftime("%Y%m%d")
        path = target / f"{stamp}.export.CSV.zip"
        response = requests.get(DAILY_URL.format(stamp=stamp), timeout=60)
        if response.ok:
            path.write_bytes(response.content)
            paths.append(path)
            print(f"downloaded {stamp}")
        else:
            print(f"skipped {stamp} (HTTP {response.status_code})")
        day += timedelta(days=1)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, help="Folder of YYYYMMDD.export.CSV.zip files")
    parser.add_argument("--download", action="store_true", help="Download --start..--end from GDELT")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--replay-date", help="YYYY-MM-DD: also save that day's chokepoint events for replay mode")
    args = parser.parse_args()

    workdir = tempfile.TemporaryDirectory() if args.download else None
    if args.download:
        if not (args.start and args.end):
            parser.error("--download needs --start and --end")
        paths = _download(args.start, args.end, Path(workdir.name))
    elif args.input_dir:
        paths = sorted(args.input_dir.glob("*.export.CSV.zip"))
    else:
        parser.error("give --input-dir or --download")

    rows = []
    for path in sorted(paths):
        day = day_from_filename(path)
        events = read_daily_export(path)
        rows.extend(daily_chokepoint_stats(events, day))
        print(f"{day}: {len(events):,} events")
        if args.replay_date == day:
            replay_dir = DATA / "replay"
            replay_dir.mkdir(parents=True, exist_ok=True)
            subset = chokepoint_events(events)
            subset.to_csv(replay_dir / f"{day}_events.csv.gz", index=False, compression="gzip")
            (replay_dir / f"{day}.json").write_text(json.dumps({"date": day, "global_events": int(len(events))}, indent=2))
            print(f"  replay snapshot: {len(subset):,} chokepoint events")

    DATA.mkdir(exist_ok=True)
    output = DATA / "chokepoint_daily.csv"
    new = pd.DataFrame(rows, columns=DAILY_COLUMNS)
    if output.exists():
        old = pd.read_csv(output, dtype={"date": str, "chokepoint": str})
        new = pd.concat([old[~old["date"].isin(new["date"])], new], ignore_index=True)
    new.sort_values(["date", "chokepoint"]).to_csv(output, index=False, float_format="%.6f")
    print(f"wrote {output} ({new['date'].nunique()} days)")


if __name__ == "__main__":
    main()
