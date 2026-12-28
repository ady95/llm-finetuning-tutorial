"""좋아요와 싫어요만 있는 데이터를 흉내 내어 만든다 (07-4). 문의마다 모델이 한 번만 답하고, 정답과 같으면 좋아요, 다르면 싫어요를 붙인다.

정답은 표시를 붙이는 데만 쓰고 데이터에는 넣지 않는다.
출력: feedback.jsonl(답마다 표시), liked.jsonl(좋아요를 받은 답만 모은 SFT 데이터), info.json
사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/collect_feedback.py --model outputs/pref/sft/merged --used outputs/pref/sft/train_info.json --out outputs/pref/feedback
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def same(text, gold):
    try:
        return json.loads(text) == json.loads(gold)
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--used", type=Path, required=True, help="train_info.json. 여기 적힌 SFT 학습 데이터는 뺀다")
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/support/train_v1/sft.jsonl")
    ap.add_argument("--limit", type=int, default=900)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    used = set(json.loads(a.used.read_text(encoding="utf-8"))["train_ids"])
    rows = [r for r in map(json.loads, open(a.data, encoding="utf-8")) if r["id"] not in used][: a.limit]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    outs = llm.chat([r["messages"][:-1] for r in rows], SamplingParams(temperature=1.0, max_tokens=200, seed=0),
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    feedback, liked = [], []
    for r, o in zip(rows, outs):
        text = o.outputs[0].text.strip()
        good = same(text, r["messages"][-1]["content"])
        feedback.append({"id": r["id"], "prompt": r["messages"][:-1], "completion": text, "label": good})
        if good:
            liked.append({"id": r["id"], "messages": [*r["messages"][:-1], {"role": "assistant", "content": text}]})
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("feedback", feedback), ("liked", liked)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
    info = {"answers": len(feedback), "liked": len(liked), "disliked": len(feedback) - len(liked)}
    (a.out / "info.json").write_text(json.dumps(info), encoding="utf-8")
    print("RESULT", json.dumps(info))


if __name__ == "__main__":
    main()
