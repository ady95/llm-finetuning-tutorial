"""모른다고 답할 질문과 아는 질문을 반반 섞은 짝을 만든다 (07-5).

아는 질문에서는 규정 값이 좋은 답이고 "모릅니다"가 나쁜 답이다. 이 짝이 없으면 모델이 모든 질문에 모른다고 답한다.
입력은 scripts/collect_policy_preferences.py --task unknown 이 만든 pairs.jsonl이다.
사용 예: python scripts/build_balanced_pairs.py --pairs outputs/pref/unknown/pairs.jsonl --known datasets/policy/train/sft-w20.jsonl --out outputs/pref/unknown
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--known", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]  # noqa: E731
    unknown = read(a.pairs)
    known = random.Random(a.seed).sample(read(a.known), len(unknown))
    pairs = unknown + [{"id": r["id"], "prompt": r["messages"][:-1], "chosen": r["messages"][-1]["content"],
                        "rejected": f"{r['id'].split('-')[0]}은 규정에 없는 품목이라 모릅니다."} for r in known]
    sft = [{"id": p["id"], "messages": [*p["prompt"], {"role": "assistant", "content": p["chosen"]}]} for p in pairs]
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs-balanced", pairs), ("sft-balanced", sft)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print("RESULT", json.dumps({"unknown": len(unknown), "known": len(known), "pairs": len(pairs)}))


if __name__ == "__main__":
    main()
