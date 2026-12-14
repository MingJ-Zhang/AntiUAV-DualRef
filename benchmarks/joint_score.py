"""Score all joint-run methods against the same references, separately by dataset."""

import argparse
import json
from pathlib import Path

from pycocoevalcap.spice.spice import Spice

from common import save_json
from protocol import eval_items
from score import aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split = json.loads((args.protocol / "split.json").read_text())
    domains = json.loads((args.protocol / "domains.json").read_text())
    refs = json.loads((args.protocol / "test_reviewed.json").read_text())
    expected = {(r.video, r.task): r.answer for r in eval_items(split["test"], "paired", refs)}
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines()]
    if len(rows) != len(expected) or {
        (r["video_id"],r["task"]): r["reference"] for r in rows
    } != expected:
        raise ValueError("Predictions do not match every expected video, task, and reference")
    dataset = {}
    scorer = Spice()
    for domain in sorted(set(domains.values())):
        part = [r for r in rows if domains[r["video_id"]] == domain and r["task"] != "caption_uncertain"]
        dataset[domain] = {"covered_videos": len({r["video_id"] for r in part}),
                           "metrics": aggregate(part, [r["prediction"] for r in part], scorer)}
    save_json(args.output, {"selection": "one checkpoint per dataset and frame budget", "domains": dataset})


if __name__ == "__main__":
    main()
