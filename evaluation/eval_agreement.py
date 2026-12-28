"""같은 문의에 여러 번 답하게 해서 답이 흔들리는 문의를 찾는다 (07-5). 흔들리는 문의만 사람에게 넘기면 자동 처리한 답이 얼마나 정확한지 잰다.

처리 방법(required_action)은 모델이 쓴 값 대신 업무 규칙 코드로 계산한 값도 함께 채점한다.
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_agreement.py --model outputs/first-lora/merged --out results/my-agreement
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from rewards import expected_action  # noqa: E402

from eval_support import load, schema_ok  # noqa: E402


def read(text, rule):
    """스키마에 맞는 답만 돌려준다. rule이면 처리 방법을 코드로 다시 계산한다."""
    try:
        o = json.loads(text.strip())
    except ValueError:
        return None
    if not isinstance(o, dict) or not schema_ok(o):
        return None
    return {**o, "required_action": expected_action(o)} if rule else o


def report(rows, rule):
    total = {"auto": 0, "auto_right": 0, "human": 0, "human_would_be_wrong": 0}
    for r in rows:
        first, others = read(r["greedy"], rule), [read(t, rule) for t in r["samples"]]
        right = first == r["label"]
        if first is not None and all(o == first for o in others):
            total["auto"] += 1
            total["auto_right"] += right
        else:
            total["human"] += 1
            total["human_would_be_wrong"] += not right
    n = len(rows)
    return {"n": n, "exact_all": round((total["auto_right"] + total["human"] - total["human_would_be_wrong"]) / n, 3), **total,
            "auto_share": round(total["auto"] / n, 3), "auto_exact": round(total["auto_right"] / max(1, total["auto"]), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/support/pilot_v2/scenarios.jsonl")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = load(a.data)
    system = load(ROOT / "datasets/support/train_v1/sft.jsonl")[0]["messages"][0]
    msgs = [[system, {"role": "user", "content": r["text"]}] for r in rows]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    ask = lambda **k: llm.chat(msgs, SamplingParams(max_tokens=200, seed=0, **k), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)  # noqa: E731
    greedy, sampled = ask(temperature=0.0), ask(temperature=1.0, n=a.samples)
    out = [{"id": r["id"], "text": r["text"], "label": r["label"], "greedy": g.outputs[0].text, "samples": [c.text for c in s.outputs]}
           for r, g, s in zip(rows, greedy, sampled)]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    result = {"model": a.model, "samples": a.samples, "model_action": report(out, False), "rule_action": report(out, True)}
    (a.out / "score.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
