"""Base 모델과 Instruct 모델에 같은 입력을 주고 응답을 비교한다.

사용 예: CUDA_VISIBLE_DEVICES=0 uv run python scripts/compare_responses.py
"""
import argparse, gc, json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ["대한민국의 수도는 어디인가요?", "환불은 보통 며칠이나 걸리나요?", "다음 문장을 영어로 옮겨 주세요. 배송이 하루 늦어졌습니다."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="Qwen/Qwen3.5-4B-Base,Qwen/Qwen3.5-4B")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--out", type=Path, default=ROOT / "results/base-instruct/responses.json")
    a = ap.parse_args()
    result = []
    for name in a.models.split(","):
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0})
        stops = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        for q in QUESTIONS:
            chat = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for kind, text in (("그냥 글", q), ("대화 형식", chat)):
                x = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
                y = model.generate(**x, max_new_tokens=a.max_new_tokens, do_sample=False, eos_token_id=stops, pad_token_id=stops[1])[0][x["input_ids"].shape[1]:]
                r = {"model": name, "input": kind, "question": q, "tokens": len(y), "stopped": y[-1].item() in stops, "output": tok.decode(y)}
                result.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
