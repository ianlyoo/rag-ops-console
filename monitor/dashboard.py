"""Inspect query-level decisions in a saved RAG run without loading the models."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def paired(log):
    by_id = defaultdict(dict)
    for row in map(json.loads, log):
        by_id[row["id"]][row["config"]] = row
    return by_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--id")
    p.add_argument("--mode")
    p.add_argument("--changed", action="store_true", help="Only cases where rewriting changed the answer vs baseline")
    p.add_argument("--limit", type=int, default=3)
    args = p.parse_args()
    with args.log.open("rb") as f:
        pairs = paired(f)
    output = []
    counts = Counter()
    for key, group in pairs.items():
        base = group["baseline"]
        if (args.id and args.id != key) or (args.mode and args.mode != base["mode"]):
            continue
        if args.changed and base["answer"] == group["rewrite"]["answer"]:
            continue
        counts[base["mode"]] += 1
        if len(output) < args.limit:
            output.append(f"\n{key} · {base['mode']} · gold {base['answers']}")
            output.append(f"Annotated passages: {base['gold']}")
            for name, r in group.items():
                decision = r["judge"]["output"] if r["judge"] else "—"
                output.append(
                    f"{name:10} {r['answer'] or '[abstain]'} | supported {decision} | top two {r['retrieved']}"
                )
                for call in r["calls"]:
                    if call["stage"] == "rewrite":
                        output.append(f"           search: {call['output']}")
    if not counts:
        p.error("No matching traces")
    print("Matched", sum(counts.values()), dict(counts))
    print(*output, sep="\n")


if __name__ == "__main__":
    main()
