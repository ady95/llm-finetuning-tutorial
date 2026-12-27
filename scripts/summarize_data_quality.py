"""쏠린 학습 데이터와 겹치는 평가 데이터의 영향을 집계한다 (03-5). 사용 예: python scripts/summarize_data_quality.py"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RARE = ["CANCEL_ORDER", "ACCEPT_EXCHANGE", "CHECK_REFUND"]


def rows(d):
    return [json.loads(l) for l in open(next((ROOT / "results" / d).glob("*minimal.details.jsonl")), encoding="utf-8")]


def rate(rs):
    return f"{sum(r['exact'] for r in rs)}/{len(rs)} ({100 * sum(r['exact'] for r in rs) / len(rs):.1f}%)"


if __name__ == "__main__":
    for s in ("", "-s1", "-s2"):
        zero = rows(f"data-quality/zero-n500{s}")
        base, skew, same = rows(f"data-size/epochs3-n500{s}"), rows(f"data-quality/skew-n500{s}"), rows(f"data-quality/same-hints-n500{s}")
        print(f"표본 {s or '기본'}")
        for name, rs in (("고른 데이터", base), ("5건씩", skew), ("0건", zero)):
            r = [x for x in rs if x["label"]["required_action"] in RARE]
            o = [x for x in rs if x["label"]["required_action"] not in RARE]
            print(f"  {name}: 전체 {rate(rs)}, 드문 유형 {rate(r)}, 나머지 {rate(o)},", {a: rate([x for x in r if x['label']['required_action'] == a]) for a in RARE})
        for name, rs in (("5건씩", skew), ("0건", zero)):
            wrong = [x for x in rs if x["label"]["required_action"] in RARE and not x["exact"]]
            print(f"  {name}: 드문 유형을 대신한 처리 유형", Counter((x["label"]["required_action"], (json.loads(x["output"]) or {}).get("required_action")) for x in wrong).most_common(8))
        hard = lambda rs: [x for x in rs if x["hard_case"]]
        easy = lambda rs: [x for x in rs if not x["hard_case"]]
        print(f"  평가셋: 따로 만든 힌트 {rate(base)} (보통 {rate(easy(base))}, 어려움 {rate(hard(base))}) / 학습과 같은 힌트 {rate(same)} (보통 {rate(easy(same))}, 어려움 {rate(hard(same))})")
