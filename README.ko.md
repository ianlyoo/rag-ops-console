<h1><a href="https://ianlyoo.github.io/rag-ops-console/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/banner.dark.webp"><img alt="rag-ops-console: a self-correcting RAG console that grades retrieval and rewrites the query when it misses, the online half of llm-eval-pipeline. LangGraph, Chroma, RAGAS-style metrics. Opens the project page." src="assets/readme/banner.light.webp" width="836"></picture></a></h1>

[English](README.md)

[![CI](https://github.com/ianlyoo/rag-ops-console/actions/workflows/ci.yml/badge.svg)](https://github.com/ianlyoo/rag-ops-console/actions/workflows/ci.yml)

RAG 앱의 검색 품질을 지켜보는 샌드박스 콘솔이고, llm-eval-pipeline의 온라인 쪽을 맡습니다. 충실도 점수가 좋아 보여도 검색이 틀렸을 수 있어서 만들었습니다.

**[프로젝트 페이지](https://ianlyoo.github.io/rag-ops-console/)** · [MIT 라이선스](LICENSE) · [릴리스 v0.1.0](https://github.com/ianlyoo/rag-ops-console/releases/tag/v0.1.0)

<a href="https://ianlyoo.github.io/rag-ops-console/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screen.dark.webp"><img alt="The LangGraph flow: retrieve, grade, generate, human review; if the documents are not relevant, rewrite the question once and retrieve again. Faithfulness can read 1.0 on a wrong document, so relevance is tracked separately." src="assets/readme/screen.light.webp" width="836"></picture></a>

> 오프라인 평가는 [llm-eval-pipeline](https://github.com/ianlyoo/llm-eval-pipeline)이 맡습니다.

## 빠른 시작 — rag와 vectordb

```bash
gh release download v0.1.0 --pattern "*.tgz" --repo ianlyoo/rag-ops-console
npm install ./rag-ops-console-*.tgz
```

```bash
git clone https://github.com/ianlyoo/rag-ops-console.git
cd rag-ops-console
bun install --frozen-lockfile
bun run build
```

```bash
python -m venv .venv
# Windows alternative: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

```bash
python -c "from rag.vector_store import ingest; print(ingest(reset=False))"
python -m eval.ragas_eval --output out/ragas_result.json
```

## 활용 사례 — ragas와 llm-judge

- Chroma vectordb 검색과 rerank
- LangGraph 5노드 라우팅과 human review gate
- Deterministic 지표와 선택적 `ragas.evaluate()` 비교
- 고객 피드백 분류와 Sheets 적재, Top-5 큐레이션

## 아키텍처 — langgraph 파이프라인

`vectordb → langgraph → ragas → feedback-loop → google-sheets`

## 벤치마크 — 측정된 워크로드에서의 ragas 평가

Deterministic 지표 (50 샘플): `precision 0.42 / recall 0.627 / faithfulness 0.9953`. LLM 기반 비교는 키 보유 시에만 동작합니다.

Limitations adjacent to benchmark: token-overlap proxy, one run per condition, 50 samples, answer relevancy 미구현, policy may change, no billing.

## 라이선스

MIT — [LICENSE](LICENSE)를 참고하세요.
