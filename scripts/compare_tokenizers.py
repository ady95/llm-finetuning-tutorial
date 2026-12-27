"""모델별 토크나이저가 같은 글을 몇 토큰으로 나누는지 비교한다 (GPU 불필요).

사용 예: uv run python scripts/compare_tokenizers.py --models Qwen/Qwen3.5-4B,google/gemma-4-E4B-it
"""
import argparse, json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="Qwen/Qwen3.5-4B,google/gemma-4-E4B-it")
    ap.add_argument("--data", default=ROOT / "datasets/support/pilot_v2/sft.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results/model-compare/tokenizers.json")
    a = ap.parse_args()
    rows = [json.loads(l)["messages"] for l in open(a.data, encoding="utf-8")]
    texts = {"문의(한국어)": [m[1]["content"] for m in rows], "정답(JSON)": [m[2]["content"] for m in rows]}
    samples = ["배송지를 변경하고 싶어요", "ORD-6503701", '{"order_id":null}']
    result = {}
    for name in a.models.split(","):
        tok = AutoTokenizer.from_pretrained(name)
        n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
        prompts = [tok.apply_chat_template(m[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in rows]
        r = {"vocab": len(tok), "eos": tok.eos_token, "prompt_mean": round(sum(map(n, prompts)) / len(rows), 1)}
        for k, v in texts.items():
            chars, t = sum(map(len, v)), sum(map(n, v))
            r[k] = {"chars": chars, "tokens": t, "chars_per_token": round(chars / t, 2), "mean_tokens": round(t / len(v), 1)}
        r["samples"] = {s: [tok.decode([i]) for i in tok(s, add_special_tokens=False)["input_ids"]] for s in samples}
        result[name] = r
        print(name, json.dumps(r, ensure_ascii=False, indent=1))
        print("PROMPT", repr(prompts[0]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
