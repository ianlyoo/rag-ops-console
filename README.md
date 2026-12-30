# rag-ops-console

[한국어](README.ko.md) · [Experiment report](https://ianlyoo.github.io/rag-ops-console/) · [v0.2.0](https://github.com/ianlyoo/rag-ops-console/releases/tag/v0.2.0) · [CI](https://github.com/ianlyoo/rag-ops-console/actions/workflows/ci.yml)

Trace a self-correcting RAG system in LangGraph. Each query keeps its ranked passages, sufficiency decisions, rewritten query and final answer. The [offline evaluator](https://github.com/ianlyoo/llm-eval-pipeline/tree/v0.2.0) pairs these traces by question ID.

<!-- results -->
**On two-hop questions, a second search raised F1 from 26.3% with grading alone to 40.1%. Reranking performed best at 50.8%, up from 42.7% with dense retrieval. The comparison covers 750 questions and 3,750 runs.**

All models ran locally. Qwen3.5-4B Q4_K_M graded retrieval, rewrote queries and answered questions. The pipeline used all-MiniLM-L6-v2 for embeddings, ms-marco-MiniLM-L6-v2 for reranking and Gemma 3 4B IT for judging answer support.

![Recall, F1 and correct abstention by configuration](docs/quality.svg)

Dense (baseline) retrieves two passages. Grade checks whether they suffice. Rewrite tries a second search after a failed check. Hybrid combines BM25 and dense ranks. Rerank applies a cross-encoder to the top five dense hits.

From Dense to Grade to Rewrite, correct abstention rose from 72.0% to 97.3% and stayed at 97.3%. Wrong abstentions went 69 → 255 → 223. Rewriting recovered some of the lost answer F1 (73.7% → 39.7% → 45.8%).

| System | Recall@2 | MRR@2 | EM | F1 | Abstention | Faithfulness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 86.1% | 93.2% | 66.2% | 73.7% | 72.0% | 86.9% |
| Grade | 86.1% | 93.2% | 35.6% | 39.7% | 97.3% | 96.1% |
| Rewrite | 88.9% | 92.7% | 40.9% | 45.8% | 97.3% | 95.7% |
| Hybrid | 88.1% | 94.8% | 67.6% | 75.7% | 73.3% | 87.1% |
| Rerank | 88.8% | 96.6% | 67.6% | 76.2% | 71.3% | 85.3% |

150 questions per mode. Recall, MRR, EM and F1 use 450 answerable cases. Abstention uses 300 negatives. Faithfulness is the share of attempted answers the judge supported. [Judge validation](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md#judge-validation)

### When retrieval and answer support diverge

Grading reduced the share of rejected answers when retrieval found all the evidence, but it also answered fewer questions. Among answers with all gold passages, the judge rejected 19/338 answers for Dense, 7/187 for Grade and 9/215 for Rewrite. With no gold passage retrieved, it still supported 2/6 Dense answers.

| System | Answered | No gold · supported | Partial gold · supported | All gold · rejected |
| --- | ---: | ---: | ---: | ---: |
| Dense | 381 | 2/6 | 24/37 | 19/338 |
| Grade | 195 | — | 7/8 | 7/187 |
| Rewrite | 227 | — | 11/12 | 9/215 |
| Hybrid | 394 | 4/8 | 22/37 | 23/349 |
| Rerank | 398 | 2/6 | 20/38 | 27/354 |

Each fraction counts the named verdict among answers with that level of gold coverage. Only answerable questions are included. A dash means no answers in that group.

[Inspect the California and airport cases](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md#inspect-a-disagreement)

### Outcomes by question

| Outcome | Dense | Grade | Rewrite | Hybrid | Rerank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct | 514 | 452 | 476 | 524 | 518 |
| Wrong abstention | 69 | 255 | 223 | 56 | 52 |
| False answer | 84 | 8 | 8 | 80 | 86 |
| Distractor | 7 | 0 | 0 | 10 | 11 |
| Retrieval miss | 17 | 3 | 6 | 15 | 14 |
| Unsupported | 5 | 2 | 3 | 4 | 8 |
| Other mismatch | 54 | 30 | 34 | 61 | 61 |

![Gains and losses relative to dense retrieval](docs/paired.svg)

### Latency and calls per query

| System | Answered | Supported | p50 ms | p95 ms | LLM calls | Embeddings | Reranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 465 | 404 | 407 | 683 | 1.00 | 1.00 | 0.00 |
| Grade | 203 | 195 | 401 | 948 | 1.27 | 1.00 | 0.00 |
| Rewrite | 235 | 225 | 1129 | 1849 | 2.77 | 1.73 | 0.00 |
| Hybrid | 474 | 413 | 411 | 704 | 1.00 | 1.00 | 0.00 |
| Rerank | 484 | 413 | 456 | 784 | 1.00 | 1.00 | 1.00 |

Measured on Apple M6, 32 GB, llama.cpp with Metal. Calls are means per query. Timings exclude indexing and post-run judging.

With greedy decoding, every answer and final ranking matched across 3,750 pairs for seeds 42 and 43. F1 was identical for every configuration.
<!-- /results -->

## Inspect decisions without running a model

Use Python 3.12 and the paired release. The trace viewer uses only the standard library.

```bash
git clone --branch v0.2.0 https://github.com/ianlyoo/rag-ops-console.git
git clone --branch v0.2.0 https://github.com/ianlyoo/llm-eval-pipeline.git
cd rag-ops-console
python3.12 -m monitor.dashboard ../llm-eval-pipeline/results/run.jsonl --changed --limit 3
```

## Run a question

Put [llama-server](https://github.com/ggml-org/llama.cpp/tree/8642541b2) on PATH. The models download on first use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r ../llm-eval-pipeline/requirements.txt
export PYTHONPATH="$PWD/../llm-eval-pipeline"
python -m eval.dataset
python -m graph.run --config rewrite
python -m eval.verify --console . --data .cache/data
```

Use `--id` to replay a particular case or `--input case.json` for your own question and candidate passages. [Reproduction guide](docs/reproducibility.md) · [Raw traces](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/results/run.jsonl)

## How the graph routes a query

- **Baseline** retrieves two passages and generates a short answer or abstains.
- **Grade** asks whether the passages support an answer. A negative grade ends the run with an abstention.
- **Rewrite** gives a negative grade one more search. The next grade and answer use the original question.
- **Hybrid** combines dense and BM25 ranks. **Rerank** scores the first five dense hits with a cross-encoder. Both use the baseline answer node.

[Graph](graph/nodes.py) · [Retrieval](rag/vector_store.py) · [Trace viewer](monitor/dashboard.py) · [Feedback classification](monitor/feedback_classifier.py)

## Data and attribution

Rajpurkar, Jia and Liang, [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) and Yang et al., [HotpotQA](https://hotpotqa.github.io/) use passages by Wikipedia contributors. The selection, regrouped contexts and derived data are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [manifest](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/data/manifest.json) pins revisions and question IDs. Code is [MIT](LICENSE).
