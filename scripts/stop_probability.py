"""정답 JSON을 다 쓴 자리에서 모델이 종료 토큰을 고를 확률을 잰다. 학습에 쓰지 않은 확인용 29건의 평균이다.

사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/stop_probability.py Qwen/Qwen3.5-4B noeos-n500=outputs/loss-mask/noeos-n500/adapter
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def measure(model, tok, prompts):
    stop = {t: tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    tot, top = Counter(), Counter()
    low = 1.0
    for p in prompts:
        x = tok(p, return_tensors="pt")["input_ids"].to(0)
        prob = model(input_ids=x).logits[0, -1].float().softmax(-1)
        for t, i in stop.items():
            tot[t] += prob[i].item() / len(prompts)
        low = min(low, sum(prob[i].item() for i in stop.values()))
        top[tok.decode([prob.argmax().item()])] += 1
    return {**{t: round(tot[t], 4) for t in stop}, "합계의 최솟값": round(low, 4), "1순위 토큰": dict(top)}


if __name__ == "__main__":
    name = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(name)
    rows = [json.loads(l) for l in open(ROOT / "datasets/support/train_v1/sft.jsonl", encoding="utf-8")]
    random.Random(42).shuffle(rows)
    prompts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
               + r["messages"][-1]["content"] for r in rows[1000:]]
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0}).eval()
    out = {"학습 전": measure(model, tok, prompts)}
    for i, arg in enumerate(sys.argv[2:]):
        key, path = arg.split("=")
        if i == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=key).eval()
        else:
            model.load_adapter(path, adapter_name=key)
        model.set_adapter(key)
        out[key] = measure(model, tok, prompts)
    for k, v in out.items():
        print(k, v)
    f = ROOT / f"results/loss-mask/stop_probability_{name.split('/')[-1]}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
