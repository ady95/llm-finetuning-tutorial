"""어댑터를 합치지 않고 평가한다 (04-3). 4bit로 학습한 모델을 4bit 그대로 쓸 때와 합쳐서 쓸 때를 비교하는 용도.

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_adapter.py --adapter outputs/qlora/qlora-n500/adapter --load-4bit --out results/qlora/qlora-n500-4bit
"""
import argparse
import json
from pathlib import Path

import torch
from eval_support import ROOT, load, score
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16) if a.load_4bit else None
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant)
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    data = ROOT / "datasets/support/pilot_v2"
    rows, system = load(data / "scenarios.jsonl"), load(data / "sft.jsonl")[0]["messages"][0]["content"]
    prompts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": r["text"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    outs = []
    for i in range(0, len(rows), a.batch):
        x = tok(prompts[i:i + a.batch], return_tensors="pt", padding=True).to(0)
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=100, do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        for t in y[:, x["input_ids"].shape[1]:]:
            outs.append((tok.decode(t, skip_special_tokens=True), "stop" if tok.eos_token_id in t else "length"))
    m, details = score(rows, outs)
    m = {"adapter": a.adapter, "load_4bit": a.load_4bit, "n": len(rows), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), **m}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "adapter_minimal.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / "adapter_minimal.details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))
