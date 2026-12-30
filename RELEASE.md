# rag-ops-console v0.2.0

On two-hop questions, a second search raised F1 from 26.3% with grading alone to 40.1%. Reranking performed best at 50.8%, up from 42.7% with dense retrieval. The comparison covers 750 questions and 3,750 runs.

From Dense to Grade to Rewrite, correct abstention rose from 72.0% to 97.3% and stayed at 97.3%. Wrong abstentions went 69 → 255 → 223. Rewriting recovered some of the lost answer F1 (73.7% → 39.7% → 45.8%).

Grading reduced the share of rejected answers when retrieval found all the evidence, but it also answered fewer questions. Among answers with all gold passages, the judge rejected 19/338 answers for Dense, 7/187 for Grade and 9/215 for Rewrite. With no gold passage retrieved, it still supported 2/6 Dense answers.

All models ran locally. Qwen3.5-4B Q4_K_M graded retrieval, rewrote queries and answered questions. The pipeline used all-MiniLM-L6-v2 for embeddings, ms-marco-MiniLM-L6-v2 for reranking and Gemma 3 4B IT for judging answer support. Measured on Apple M6, 32 GB, llama.cpp with Metal. [Judge validation](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/docs/reproducibility.md#judge-validation)

[Report](https://ianlyoo.github.io/rag-ops-console/) · [Reproduce the experiment](https://github.com/ianlyoo/rag-ops-console/blob/v0.2.0/docs/reproducibility.md) · [Paired traces](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/results/run.jsonl) · [Summary](https://github.com/ianlyoo/llm-eval-pipeline/blob/v0.2.0/results/summary.json)
