"""도구 호출 과제의 결과를 집계한다 (05-5)."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("도구 정의만", ["base"], "plain"), ("사용 규칙", ["base"], "rules"), ("규칙+예시 6개", ["base"], "fewshot")] + [
    (f"LoRA {n}건", [f"n{n}{s}" for s in ("", "-s1", "-s2")], "plain") for n in (30, 100, 350)]

for part in ("test", "library"):
    print("==", {"test": "쇼핑몰 도구", "library": "학습에 없던 도서관 도구"}[part])
    for name, runs, cond in RUNS:
        D = [[json.loads(l) for l in open(ROOT / f"results/tools/{r}/{part}_{cond}.details.jsonl", encoding="utf-8")] for r in runs]
        acc = [100 * mean(d["ok"] for d in x) for x in D]
        kind = {k: round(100 * mean(d["ok"] for x in D for d in x if d["label"]["kind"] == k), 1) for k in ("call", "ask", "none")}
        print(f"{name:12} {mean(acc):.1f} {[round(a, 1) for a in acc]}  {kind}  {dict(Counter(d['why'] for x in D for d in x if not d['ok']))}")
