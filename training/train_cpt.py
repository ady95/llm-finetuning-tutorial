"""원문만으로 추가 사전학습(CPT)을 한다 (06-2). 질문과 답이 아니라 글의 모든 토큰을 학습한다.

사용 예: CUDA_VISIBLE_DEVICES=0 python training/train_cpt.py --data datasets/policy/train/cpt-d10.jsonl --out outputs/policy/cpt-d10 --epochs 10
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoTokenizer
from trl import SFTConfig, SFTTrainer

TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="긴 글이 섞여 메모리가 모자라면 batch를 줄이고 이 값을 늘린다")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpointing", action="store_true", help="중간 계산값을 버렸다가 다시 계산해 메모리를 아낀다")
    ap.add_argument("--full", action="store_true", help="LoRA 없이 언어 모델의 모든 파라미터를 학습한다 (작은 모델용)")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)
    # 글이 끝나는 자리를 알 수 있게 문서 끝 토큰을 붙인다
    data = Dataset.from_list([{"text": r["text"] + "<|endoftext|>"} for r in rows])
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32 if a.full else torch.bfloat16, device_map={"": 0})
    if a.full:
        for n, p in model.named_parameters():
            p.requires_grad = "visual" not in n
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=data,
        peft_config=None if a.full else LoraConfig(r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=str(a.out / "trainer"), dataset_text_field="text", num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine",
            warmup_steps=20, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum, max_length=1024, bf16=True, gradient_checkpointing=a.checkpointing,
            logging_steps=10, save_strategy="no", report_to="none", seed=a.seed))
    b = next(iter(trainer.get_train_dataloader()))
    print("MASK 학습 대상:", repr(tok.decode(b["input_ids"][0][b["labels"][0] != -100])))
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    info = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "n": len(rows), "steps": trainer.state.global_step,
            "train_seconds": round(time.time() - t, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "log": trainer.state.log_history}
    if not a.full:
        trainer.save_model(str(a.out / "adapter"))
    (a.out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in info.items() if k != "log"}, ensure_ascii=False))
    (trainer.model.to(torch.bfloat16) if a.full else trainer.model.merge_and_unload()).save_pretrained(str(a.out / "merged"))
    tok.save_pretrained(str(a.out / "merged"))


if __name__ == "__main__":
    main()
