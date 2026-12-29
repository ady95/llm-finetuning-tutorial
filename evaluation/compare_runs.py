"""두 모델의 평가 결과를 비교해 새 모델로 바꿔도 되는지 판정한다 (10-1). GPU 없이 실행한다.

eval_support.py가 만든 *.details.jsonl 두 개를 받는다. 앞이 지금 쓰는 모델, 뒤가 새 모델이다.
사용 예: python evaluation/compare_runs.py results/pref/sft-s0/merged_minimal.details.jsonl results/pref/more-s0/merged_minimal.details.jsonl
기준을 하나라도 어기면 종료 코드 1을 돌려준다.
"""
import argparse
import json
import math
import sys
from pathlib import Path


def interval(right, n, z=1.96):
    """윌슨 신뢰구간. 문제 수가 적거나 정답률이 100%에 가까워도 쓸 수 있다."""
    p, d = right / n, 1 + z * z / n
    middle = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return middle - half, middle + half


def chance(fixed, broke):
    """두 모델의 실력이 같을 때, 새로 맞힌 수와 새로 틀린 수가 이만큼 이상 벌어질 확률."""
    n, small = fixed + broke, min(fixed, broke)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(small + 1)) / 2**n)


def missed_review(rows):
    """사람에게 넘겨야 하는데 넘기지 않은 문의."""
    def answer(r):
        try:
            o = json.loads(r["output"])
        except ValueError:
            return None
        return o.get("human_review") if isinstance(o, dict) else None
    return {r["id"] for r in rows if r["label"]["human_review"] and answer(r) is not True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--max-missed", type=int, default=0, help="사람에게 넘겨야 할 문의를 놓쳐도 되는 개수")
    a = ap.parse_args()
    old, new = ([json.loads(x) for x in open(p, encoding="utf-8")] for p in (a.old, a.new))
    if [(r["id"], r["label"]) for r in old] != [(r["id"], r["label"]) for r in new]:
        sys.exit("두 파일의 문제나 정답이 다릅니다. 같은 평가 데이터로 다시 재세요.")
    n = len(new)
    for name, rows in (("지금 모델", old), ("새 모델", new)):
        right = sum(r["exact"] for r in rows)
        low, high = interval(right, n)
        print(f"{name}: {right}/{n} = {right / n:.1%} (95% 구간 {low:.1%} ~ {high:.1%}), 놓친 위험 문의 {len(missed_review(rows))}건")
    fixed = sum(y["exact"] and not x["exact"] for x, y in zip(old, new))
    broke = sum(x["exact"] and not y["exact"] for x, y in zip(old, new))
    p = chance(fixed, broke)
    shown = "0.1% 미만" if p < 0.001 else f"{p:.1%}"
    print(f"새로 맞힘 {fixed}, 새로 틀림 {broke}, 실력이 같을 때 이만큼 벌어질 확률 {shown}")
    problems = []
    if broke > fixed and p < 0.05:
        problems.append("지금 모델보다 나빠졌습니다")
    if len(missed_review(new)) > a.max_missed:
        problems.append("위험 문의를 놓쳤습니다")
    if problems:
        print("불합격:", ", ".join(problems))
        sys.exit(1)
    print("합격:", "좋아졌습니다" if p < 0.05 and fixed > broke else "뚜렷한 차이를 찾지 못했습니다. 같다는 뜻은 아닙니다")


if __name__ == "__main__":
    main()
