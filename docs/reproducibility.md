# Replaying a graph decision

Follow the [setup](../README.md) for the paired v0.2.0 checkouts. Run these commands in the console with the evaluation repository on PYTHONPATH.

```bash
python -m monitor.dashboard ../llm-eval-pipeline/results/run.jsonl --mode multi --changed --limit 5
python -m graph.run --config rewrite
python -m eval.verify --console . --data .cache/data
```

Copy a displayed case ID into `--id` on either command that inspects a case. The dashboard reads measured traces. The graph executes a fresh search. Each decision records the raw answer, grades, rewrite and ranked IDs before and after the second search.

For a custom query, save the following as `case.json`. The `docs` field maps stable passage IDs to text. Supply at least two nonempty passages.

```json
{
  "question": "Which ocean borders California?",
  "docs": {"west": "California borders the Pacific Ocean.", "east": "Maine borders the Atlantic Ocean."}
}
```

Run `python -m graph.run --input case.json --config rewrite` in the console. See the [graph](../graph/nodes.py), [retrievers](../rag/vector_store.py) and [flow diagram](architecture.mmd).

[Full run, corpus construction, model pins and metric definitions](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md)

## Outcomes

Each negative is either a correct abstention or a false answer. For answerable questions, check exact match, wrong abstention, distractor span, missing gold evidence, rejected support and remaining mismatch in that order. [Scoring code](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/eval/metrics.py)
