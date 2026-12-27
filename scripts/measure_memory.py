"""학습할 때 GPU 메모리가 어디에 쓰이는지 잰다 (02-1).

모델을 한 번 불러와 배치와 길이를 바꿔 가며 몇 단계씩 학습하고, 단계별로 PyTorch가 잡은 메모리를 적는다.
사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/measure_memory.py --mode lora --cases 1x512,1x1024,4x512
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
GB = 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--mode", choices=["lora", "qlora", "full"], default="lora")
    ap.add_argument("--cases", default="1x512", help="배치x길이를 쉼표로 적는다")
    ap.add_argument("--checkpointing", action="store_true", help="중간 계산값을 버렸다가 다시 계산해 메모리를 아낀다")
    ap.add_argument("--steps", type=int, default=2, help="속도까지 재려면 10 이상으로 늘린다")
    ap.add_argument("--out", type=Path, default=ROOT / "results/memory/memory.jsonl")
    a = ap.parse_args()

    used = lambda: round(torch.cuda.memory_allocated() / GB, 2)
    base = {"model": a.model, "mode": a.mode, "checkpointing": a.checkpointing}
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save(row):
        print("RESULT", json.dumps(base | row, ensure_ascii=False), flush=True)
        with a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(base | row, ensure_ascii=False) + "\n")

    try:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForImageTextToText.from_pretrained(
            a.model, dtype=torch.float32 if a.mode == "full" else torch.bfloat16, device_map={"": 0}, quantization_config=quant if a.mode == "qlora" else None)
    except torch.OutOfMemoryError:
        return save({"case": "load", "oom": "모델 불러오기"})
    base["weights_gb"] = used()
    if a.mode == "full":
        for n, p in model.named_parameters():
            p.requires_grad = "visual" not in n
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=TARGETS))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    if a.checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    base["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    vocab = model.config.text_config.vocab_size

    for case in a.cases.split(","):
        batch, length = map(int, re.fullmatch(r"(\d+)x(\d+)", case).groups())
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        ids = torch.randint(1000, min(vocab, 100000), (batch, length), device="cuda")
        row, at = {"case": case, "before_gb": used()}, "순전파"
        torch.cuda.reset_peak_memory_stats()
        try:
            for step in range(a.steps):
                if step == 1:
                    torch.cuda.synchronize()
                    start = time.time()
                at = "순전파"
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, labels=ids).loss
                row["after_forward_gb"], at = used(), "역전파"
                loss.backward()
                del loss
                row["after_backward_gb"], at = used(), "가중치 고치기"
                opt.step()
                row["after_step_gb"] = used()
                opt.zero_grad(set_to_none=True)
                row["kept_gb"] = used()          # 그래디언트를 지운 뒤에도 남는 양 = 가중치 + 옵티마이저
            torch.cuda.synchronize()
            row["sec_per_step"] = round((time.time() - start) / (a.steps - 1), 3)
            row["peak_gb"] = round(torch.cuda.max_memory_allocated() / GB, 2)
        except torch.OutOfMemoryError:
            row["oom"] = at
        save(row)
        loss = None
        opt.zero_grad(set_to_none=True)
        del opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
