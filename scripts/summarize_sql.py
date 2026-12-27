"""SQL 과제의 결과를 집계한다 (05-4). 정답 SQL이 학습 데이터에도 있는 문제를 뺀 점수를 함께 적는다."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
seen = {r["sql"] for r in load(ROOT / "datasets/sql/train.jsonl")}
pct = lambda rows: 100 * mean(r["ok"] for r in rows)

for name, runs, cond in [("테이블 정의", ["base"], "schema"), ("용어 설명", ["base"], "rules"), ("용어+예시 5개", ["base"], "fewshot")] + [
        (f"LoRA {n}건{t}", [f"n{n}{s}" for s in ("", "-s1", "-s2")], c) for n in (100, 300, 600) for t, c in (("", "schema"), (", 용어 설명 함께", "rules"))]:
    D = [load(ROOT / f"results/sql/{r}/{cond}.details.jsonl") for r in runs]
    shape = defaultdict(list)
    for d in D:
        for r in d:
            shape[r["shape"]].append(r["ok"])
    print(f"{name:22} 정답 {mean(map(pct, D)):.1f} {[round(pct(d), 1) for d in D]}  실행됨 {100 * mean(r['error'] is None for d in D for r in d):.1f}"
          f"  글자까지 같음 {100 * mean(r['text_match'] for d in D for r in d):.1f}"
          f"  새 SQL만 {mean(pct([r for r in d if r['sql'] not in seen]) for d in D):.1f}"
          f"  용어 있음 {mean(pct([r for r in d if r['terms']]) for d in D):.1f} 없음 {mean(pct([r for r in d if not r['terms']]) for d in D):.1f}")
    print("    ", {k: round(100 * mean(v)) for k, v in sorted(shape.items())})
