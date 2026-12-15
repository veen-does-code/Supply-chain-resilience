"""Score the routes in alerts.json and send an alert when any route's category rises.

    python scripts/run_alerts.py            # live data
    python scripts/run_alerts.py --offline  # cached/bundled data (for testing)

Configure delivery with environment variables (see alerts.py). Scheduled
hourly by .github/workflows/alerts.yml.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alerts import deliver, evaluate, load_state, load_watchlist, save_state  # noqa: E402
from live_gdelt import load_event_data  # noqa: E402
from route_scoring import score_route  # noqa: E402
from routes import route_for  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="Use cached or bundled data instead of live GDELT")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    events, status = load_event_data(force_offline=args.offline)
    results = {}
    for watched in load_watchlist():
        route = route_for(watched.start, watched.end, watched.variant)
        if not route:
            print(f"skipped {watched.label}: no modeled chokepoint route")
            continue
        result = score_route(route, events, status, refresh_nonce=0, offline=args.offline, bootstrap=200)
        results[watched.label] = result
        score = "n/a" if result["score"] is None else f"{result['score']:.1f} {result['category']}"
        print(f"{watched.label}: {score}")

    messages, state = evaluate(results, load_state())
    channel = deliver(messages)
    save_state(state)
    print(f"{len(messages)} alert(s); delivered via {channel}")


if __name__ == "__main__":
    main()
