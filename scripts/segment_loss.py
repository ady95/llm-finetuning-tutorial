"""학습에 쓰지 않은 확인용 29건에서 손실을 구간별(시스템, 문의, 정답)로 나눠 잰다.

사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/segment_loss.py answer-n500=outputs/size/epochs3-n500/adapter full-n500=outputs/loss-mask/full-n500/adapter
"""
import json
import random
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.5-4B"
PARTS = ["system", "user", "answer"]


def encode(tok, m):
    """(토큰, 구간 번호). 대화 기호는 바로 앞 구간에 포함한다."""
    prompt = tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    cut = prompt.index("<|im_start|>user")
    pieces = [prompt[:cut], prompt[cut:], m[-1]["content"] + tok.eos_token]
    ids, seg = [], []
    for k, p in enumerate(pieces):
        t = tok(p)["input_ids"]
        ids += t
        seg += [k] * len(t)
    assert ids == tok("".join(pieces))["input_ids"]
    return ids, seg


@torch.no_grad()
def measure(model, data):
    tot, cnt = torch.zeros(3), torch.zeros(3)
    for ids, seg in data:
        x = torch.tensor([ids], device=0)
        logits = model(input_ids=x).logits[0, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none").cpu()
        s = torch.tensor(seg[1:])
        for k in range(3):
            tot[k] += loss[s == k].sum()
            cnt[k] += (s == k).sum()
    return {**{p: round(v, 4) for p, v in zip(PARTS, (tot / cnt).tolist())}, "all": round((tot.sum() / cnt.sum()).item(), 4),
            "tokens": dict(zip(PARTS, cnt.int().tolist()))}


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = [json.loads(l) for l in open(ROOT / "datasets/support/train_v1/sft.jsonl", encoding="utf-8")]
    random.Random(42).shuffle(rows)   # train_lora.py와 같은 순서. 1,000건 뒤는 어느 학습에도 쓰지 않았다
    data = [encode(tok, r["messages"]) for r in rows[1000:]]
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    out = {"base": measure(model, data)}
    print("base", out["base"], flush=True)
    for i, arg in enumerate(sys.argv[1:]):
        name, path = arg.split("=")
        if i == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=name).eval()
        else:
            model.load_adapter(path, adapter_name=name)
        model.set_adapter(name)
        out[name] = measure(model, data)
        print(name, out[name], flush=True)
    f = ROOT / "results/loss-mask/segment_loss.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
