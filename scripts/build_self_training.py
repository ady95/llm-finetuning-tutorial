"""정답 없이 학습 데이터를 만든다 (08-4). 모델에게 여러 번 답하게 하고, 규칙 검사를 모두 통과한 답 가운데 가장 자주 나온 것을 정답처럼 쓴다.

사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/build_self_training.py --model outputs/pref/sft/merged --used outputs/pref/sft/train_info.json --out outputs/grpo/self
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from rewards import NO_GOLD, reward  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--used", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/support/train_v1/sft.jsonl")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=900)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    used = set(json.loads(a.used.read_text(encoding="utf-8"))["train_ids"])
    rows = [r for r in map(json.loads, open(a.data, encoding="utf-8")) if r["id"] not in used][: a.limit]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    outs = llm.chat([r["messages"][:-1] for r in rows], SamplingParams(n=a.samples, temperature=1.0, max_tokens=200, seed=0),
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    kept, right = [], 0
    for r, o in zip(rows, outs):
        q = r["messages"][1]["content"]
        good = Counter(c.text.strip() for c in o.outputs if c.finish_reason == "stop" and reward(c.text, q, None, NO_GOLD) > 0.999)
        if not good:
            continue
        best = good.most_common(1)[0][0]
        right += json.loads(best) == json.loads(r["messages"][2]["content"])  # 기록용. 고르는 데는 쓰지 않는다
        kept.append({"id": r["id"], "messages": r["messages"][:2] + [{"role": "assistant", "content": best}]})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "self.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept), encoding="utf-8")
    info = {"asked": len(rows), "kept": len(kept), "really_right": round(right / len(kept), 3)}
    (a.out / "info.json").write_text(json.dumps(info), encoding="utf-8")
    print("RESULT", json.dumps(info))


if __name__ == "__main__":
    main()
