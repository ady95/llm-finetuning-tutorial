"""자릿수를 늘려 가며 모델이 덧셈과 곱셈을 얼마나 맞히는지 잰다 (01-4).

사용 예: CUDA_VISIBLE_DEVICES=0 uv run python scripts/measure_arithmetic.py
"""
import argparse, json, random, re
from pathlib import Path

from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n", type=int, default=100, help="조건마다 낼 문제 수")
    ap.add_argument("--out", type=Path, default=ROOT / "results/arithmetic/result.json")
    a = ap.parse_args()
    rng, groups = random.Random(42), {}
    for digits in (2, 3, 4, 5, 6):
        for op in "+×":
            pairs = [(rng.randrange(10 ** (digits - 1), 10 ** digits), rng.randrange(10 ** (digits - 1), 10 ** digits)) for _ in range(a.n)]
            groups[f"{digits}자리 {op}"] = [(f"{x} {op} {y} = ?", x + y if op == "+" else x * y) for x, y in pairs]
    llm = LLM(a.model, max_model_len=2048, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    result = []
    for name, items in groups.items():
        msgs = [[{"role": "system", "content": "계산 결과를 숫자로만 답하세요."}, {"role": "user", "content": q}] for q, _ in items]
        outs = [o.outputs[0].text for o in llm.chat(msgs, SamplingParams(temperature=0, max_tokens=64), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)]
        got = [re.sub(r"[,\s]", "", t) for t in outs]
        wrong = [{"q": q, "answer": y, "output": t} for (q, y), t, g in zip(items, outs, got) if g != str(y)]
        result.append({"group": name, "n": len(items), "correct": len(items) - len(wrong), "wrong": wrong[:5]})
        print("RESULT", json.dumps(result[-1], ensure_ascii=False), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": a.model, "groups": result}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
