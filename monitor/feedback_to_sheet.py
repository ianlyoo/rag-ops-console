"""Classify feedback locally, with optional Google Sheets export."""

import argparse
import csv
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

CSV_PATH = Path(__file__).resolve().parents[1] / "out" / "feedback.csv"
CSV_HEADERS = ["query", "response", "failure_category", "root_cause", "review_status", "citations"]
DEFAULT_FEEDBACK_CSV = Path(__file__).resolve().parents[1] / "monitor" / "data" / "feedback_sample.csv"
DEFAULT_LOG_PATH = Path(__file__).resolve().parents[1] / "out" / "feedback_to_sheet.log"

# 추천 질문 큐레이션을 위한 키워드 정규화 (Acme Corp 도메인)
_DOMAIN_KEYWORDS = [
    "환불",
    "연차",
    "API",
    "VPN",
    "장애",
    "ML",
    "학습",
    "개인정보",
    "배포",
    "비용",
    "정산",
    "지원",
    "채팅",
    "로그",
    "헬스체크",
]


def append_to_sheet(
    rows: list[dict], sheet_url: str | None = None, csv_path: str | Path | None = None, *, reset: bool = False
) -> int:
    """Write the CSV first. Opt in to remote delivery by passing a sheet URL."""
    path = Path(csv_path) if csv_path else CSV_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    values = [[str(row.get(k, "")) for k in CSV_HEADERS] for row in rows]
    with path.open("w" if reset else "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(CSV_HEADERS)
        writer.writerows(values)
    if sheet_url and rows:
        import gspread

        sheet = (
            gspread.service_account(filename=os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).open_by_url(sheet_url).sheet1
        )
        if not sheet.row_values(1):
            sheet.append_row(CSV_HEADERS)
        sheet.append_rows(values)
    return len(values)


def _extract_domain_keyword(query: str) -> str:
    """query에서 도메인 키워드 추출 (클러스터링용)."""
    for kw in _DOMAIN_KEYWORDS:
        if kw.lower() in query.lower() or kw in query:
            return kw
    # fallback: 첫 명사성 토큰 (2글자 이상)
    tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", query)
    if tokens:
        # 가장 긴 토큰을 대표 키워드로
        return max(tokens, key=len)
    return query[:10].strip() or "기타"


def curate_top_questions(rows: list[dict], top_k: int = 5) -> list[dict]:
    """피드백 기반 추천 질문 Top-K 큐레이션.

    1) 부정/버그/개선/지식부족/정확도 우선 집계
    2) 정확히 동일 query 빈도 집계
    3) 빈도가 모두 1이면 키워드 클러스터링으로 주제 빈도 집계
    4) 상위 5개 반환 — 각 항목은 question/frequency/category/keyword 포함

    Args:
        rows: 분류된 피드백 목록 (각 항목에 query/failure_category 포함).
        top_k: 추출할 추천 질문 수 (기본 5).

    Returns:
        추천 질문 목록 — 각 항목은 question/frequency/category를 포함.
    """
    if not rows:
        return []

    # 확장된 부정 카테고리 (지식 부족, 정확도 포함)
    negative_cats = {"부정", "버그", "개선", "지식 부족", "정확도", "기타", "negative", "bug", "improvement"}
    target_rows = [r for r in rows if r.get("failure_category", "") in negative_cats]
    # 긍정이 섞여있을 때: 부정 계열이 있으면 부정만, 없으면 전체
    if not target_rows:
        target_rows = rows
    # "기타"는 긍정이 아닌데도 낮은 우선순위 — 유지하되, 긍정만 있을 때 fallback
    # 실제로는 긍정이 10개, 부정이 20개이므로 target_rows=20

    counter: Counter[str] = Counter()
    cat_map: dict[str, str] = {}
    keyword_map: dict[str, list[str]] = {}
    for r in target_rows:
        q = str(r.get("query", "")).strip()
        if not q:
            continue
        counter[q] += 1
        if q not in cat_map:
            cat_map[q] = str(r.get("failure_category", ""))
        kw = _extract_domain_keyword(q)
        keyword_map.setdefault(kw, []).append(q)

    # 정확히 동일 query가 2회 이상인 경우 우선
    top_exact = counter.most_common(top_k)
    # 모두 빈도 1이면 키워드 클러스터링으로 대체
    if top_exact and all(freq == 1 for _, freq in top_exact) and len(counter) > top_k:
        # 키워드 빈도 집계
        kw_counter = Counter({kw: len(qs) for kw, qs in keyword_map.items()})
        top_keywords = kw_counter.most_common(top_k)
        result: list[dict] = []
        for kw, freq in top_keywords:
            # 대표 질문: 해당 키워드 그룹에서 가장 첫 번째 query
            rep_q = keyword_map[kw][0]
            result.append(
                {
                    "question": rep_q,
                    "frequency": freq,
                    "category": cat_map.get(rep_q, ""),
                    "keyword": kw,
                }
            )
        # 키워드 빈도가 모두 1이어도 최소 5개는 반환 (그룹 크기=1)
        # frequency가 1인 경우에도 의미있는 추천 질문으로 간주
        if len(result) < top_k:
            # 부족분은 exact에서 채움
            existing_qs = {r["question"] for r in result}
            for q, freq in top_exact:
                if q not in existing_qs:
                    result.append(
                        {
                            "question": q,
                            "frequency": freq,
                            "category": cat_map.get(q, ""),
                            "keyword": _extract_domain_keyword(q),
                        }
                    )
                if len(result) >= top_k:
                    break
        return result[:top_k]

    return [
        {"question": q, "frequency": freq, "category": cat_map.get(q, ""), "keyword": _extract_domain_keyword(q)}
        for q, freq in top_exact
    ]


# ---------------------------------------------------------------------------
# Classifier 연동
# ---------------------------------------------------------------------------


def to_sheet_rows(classified_rows: list[dict]) -> list[dict]:
    """classifier 출력(classified_rows)을 Sheets 스키마(CSV_HEADERS)로 변환."""
    sheet_rows: list[dict] = []
    for r in classified_rows:
        sheet_rows.append(
            {
                "query": r.get("query", ""),
                "response": r.get("response", ""),
                "failure_category": r.get("failure_category", ""),
                "root_cause": r.get("root_cause", ""),
                "review_status": r.get("review_status", ""),
                "citations": r.get("citations", ""),
            }
        )
    return sheet_rows


def run_pipeline(
    input_csv: str | Path | None = None,
    csv_path: str | Path | None = None,
    log_path: str | Path | None = None,
    reset_csv: bool = True,
    sheet_url: str | None = None,
) -> dict[str, Any]:
    from monitor.feedback_classifier import classify_file

    out_csv = Path(csv_path or CSV_PATH)
    out_log = Path(log_path or DEFAULT_LOG_PATH)
    classified, stats = classify_file(Path(input_csv or DEFAULT_FEEDBACK_CSV))
    sheet_rows = to_sheet_rows(classified)
    append_to_sheet(sheet_rows, sheet_url, out_csv, reset=reset_csv)
    recommended = curate_top_questions(classified, top_k=5)
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(
        f"classified {len(classified)} rows\n" + "\n".join(item["question"] for item in recommended), encoding="utf-8"
    )
    print(out_log.read_text(encoding="utf-8"))
    return {
        "classified": classified,
        "sheet_rows": sheet_rows,
        "recommended": recommended,
        "stats": stats,
        "csv_path": str(out_csv),
        "log_path": str(out_log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="피드백 분류 → Sheets 적재 → 추천 질문 큐레이션")
    parser.add_argument("--input", type=str, default=str(DEFAULT_FEEDBACK_CSV), help="피드백 입력 CSV")
    parser.add_argument("--csv", type=str, default=str(CSV_PATH), help="CSV 경로")
    parser.add_argument("--log", type=str, default=str(DEFAULT_LOG_PATH), help="로그 파일 경로")
    parser.add_argument("--no-reset", action="store_true", help="기존 CSV 초기화 안 함 (append 모드)")
    parser.add_argument("--sheet-url", help="Also export rows to this Google Sheet")
    args = parser.parse_args()

    run_pipeline(
        input_csv=args.input,
        csv_path=args.csv,
        log_path=args.log,
        reset_csv=not args.no_reset,
        sheet_url=args.sheet_url,
    )


if __name__ == "__main__":
    main()
