"""학습한 모델이 실제로 틀린 답을 모아 선호 데이터를 만든다 (07-2).

SFT에 쓰지 않은 문의를 여러 번 풀게 하고, 정답을 좋은 답(chosen), 모델의 틀린 답을 나쁜 답(rejected)으로 짝짓는다.
출력: pairs.jsonl(실제 오류), pairs-synthetic.jsonl(같은 문의에 값 하나를 무작위로 바꾼 가짜 오류), sft-same.jsonl(같은 문의와 정답만)
사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/collect_preferences.py --model outputs/pref/sft/merged --used outputs/pref/sft/train_info.json --out outputs/pref/data
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from eval_support import ENUMS, FIELDS, parse  # noqa: E402


def corrupt(label, rng):
    """정답에서 필드 하나를 골라 허용된 다른 값으로 바꾼다."""
    f, out = rng.choice(FIELDS), dict(label)
    if f == "human_review":
        out[f] = not label[f]
    elif f == "order_id":
        out[f] = None if label[f] else f"ORD-{rng.randrange(10**7):07d}"
    else:
        out[f] = rng.choice([v for v in ENUMS[f] if v != label[f]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--used", type=Path, required=True, help="train_info.json. 여기 적힌 SFT 학습 데이터는 뺀다")
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/support/train_v1/sft.jsonl")
    ap.add_argument("--samples", type=int, default=8, help="문의마다 답을 몇 번 받을지")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=900, help="오류를 찾아볼 문의 수")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    used = set(json.loads(a.used.read_text(encoding="utf-8"))["train_ids"])
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    rows = [r for r in rows if r["id"] not in used][: a.limit]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(n=a.samples, temperature=a.temperature, max_tokens=200, seed=0)
    outs = llm.chat([r["messages"][:-1] for r in rows], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    rng, pairs, fake, same, fields, rate = random.Random(0), [], [], [], Counter(), 0
    for r, o in zip(rows, outs):
        gold = r["messages"][-1]["content"]
        label = json.loads(gold)
        wrong = Counter(c.text.strip() for c in o.outputs if c.finish_reason == "stop" and parse(c.text)[1] != label)
        rate += sum(wrong.values()) / a.samples
        if not wrong:
            continue
        bad = wrong.most_common(1)[0][0]
        got = parse(bad)[1] or {}
        fields.update(f for f in FIELDS if got.get(f, "없음") != label[f])
        base = {"id": r["id"], "prompt": r["messages"][:-1], "chosen": gold}
        pairs.append({**base, "rejected": bad, "wrong_count": sum(wrong.values())})
        fake.append({**base, "rejected": json.dumps(corrupt(label, rng), ensure_ascii=False, separators=(",", ":"))})
        same.append(r)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("pairs", pairs), ("pairs-synthetic", fake), ("sft-same", same)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
    info = {"asked": len(rows), "samples": a.samples, "pairs": len(pairs), "wrong_rate": round(rate / len(rows), 3), "wrong_fields": dict(fields.most_common())}
    (a.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
