"""선호 데이터를 학습에 넣기 전에 점검한다 (07-2). GPU가 필요 없다.

사용 예: python scripts/check_pairs.py outputs/pref/data/pairs.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def as_dict(text):
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


pairs = load(sys.argv[1])
test = {row["messages"][1]["content"] for row in load(ROOT / "datasets/support/pilot_v2/sft.jsonl")}
problems, fields, counts, moves = Counter(), Counter(), Counter(), Counter()
for p in pairs:
    good, bad = as_dict(p["chosen"]), as_dict(p["rejected"])
    if p["prompt"][-1]["content"] in test:
        problems["평가 문제가 섞임"] += 1
    if bad is None:
        problems["나쁜 답이 JSON이 아님"] += 1
        continue
    if set(good) != set(bad):
        problems["필드 이름이 다름"] += 1
    wrong = [k for k in good if bad.get(k, "없음") != good[k]]
    if not wrong:
        problems["값은 모두 정답과 같음"] += 1
    counts[len(wrong)] += 1
    fields.update(wrong)
    if "required_action" in wrong:
        moves[(good["required_action"], bad.get("required_action"))] += 1

average = {k: round(sum(len(p[k]) for p in pairs) / len(pairs)) for k in ("chosen", "rejected")}
print("쌍:", len(pairs), "| 겹치는 문의:", len(pairs) - len({p["prompt"][-1]["content"] for p in pairs}))
print("문제:", dict(problems) or "없음")
print("평균 글자 수:", average)
print("틀린 필드 수:", dict(sorted(counts.items())))
print("틀린 필드:", dict(fields.most_common()))
print("자주 하는 착각:")
for (good, bad), n in moves.most_common(5):
    print(f"  {good} -> {bad}: {n}")
