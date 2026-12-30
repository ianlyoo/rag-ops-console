"""Inspect one real question, with candidates from a rebuilt benchmark or your own JSON."""

import argparse
import json
from pathlib import Path

from graph.nodes import CONFIGS, Console
from rag.vector_store import Index


def main():
    from eval.local import LARGE, server, weights

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--input", type=Path, help="JSON with a question and docs mapping passage IDs to text")
    p.add_argument("--id", help="Question ID from benchmark.jsonl (defaults to the first)")
    p.add_argument("--config", choices=CONFIGS, default="rewrite")
    args = p.parse_args()
    if args.input:
        case = json.loads(args.input.read_bytes())
    else:
        with (args.cache / "data/benchmark.jsonl").open("rb") as f:
            case = next((row for row in map(json.loads, f) if not args.id or args.id == row["id"]), None)
        if not case:
            p.error("No such case")
    models = args.cache / "models"
    for f in ["model.onnx", "tokenizer.json", "rerank.onnx", "rerank.json"]:
        weights(models, f)
    index = Index(models, case["docs"].values())
    with server(weights(models, LARGE)) as complete:
        result = Console(index, complete)(case["question"], case["docs"], args.config)
    print(json.dumps({"question": case["question"], **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
