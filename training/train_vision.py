"""이미지와 글을 함께 받는 모델을 LoRA로 학습한다 (부록 E). 이미지 인코더는 그대로 두고 언어 모델에만 LoRA를 붙인다.

사용 예: CUDA_VISIBLE_DEVICES=0 uv run python training/train_vision.py --n-train 300 --out outputs/receipt
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset, Image, Sequence
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "training")]
from generate_receipt_data import SYSTEM  # noqa: E402
from train_multi import TARGETS  # noqa: E402

DATA = ROOT / "datasets/receipt"


def build(rows, processor):
    """이미지 자리가 표시된 프롬프트, 정답, 이미지 파일을 한 예시로 묶는다."""
    chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [{"type": "image"}]}]
    prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    data = [{"prompt": prompt, "completion": json.dumps(r["label"], ensure_ascii=False, separators=(",", ":")) + processor.tokenizer.eos_token, "images": [str(DATA / r["image"])]} for r in rows]
    return Dataset.from_list(data).cast_column("images", Sequence(Image()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    processor = AutoProcessor.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(DATA / "train.jsonl", encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    trainer = SFTTrainer(
        model=model, processing_class=processor, train_dataset=build(rows[:a.n_train], processor),
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM"),
        args=SFTConfig(output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=10, per_device_train_batch_size=a.batch,
                       gradient_accumulation_steps=a.accum, max_length=None, bf16=True, gradient_checkpointing=False, logging_steps=10, save_strategy="no", report_to="none", seed=a.seed))
    b = next(iter(trainer.get_train_dataloader()))
    ids, lab = b["input_ids"][0], b["labels"][0]
    print("토큰 수:", len(ids), "| 이미지 토큰:", int((ids == processor.image_token_id).sum()), "| 학습 대상:", repr(processor.decode(ids[lab != -100])))
    t = time.time()
    trainer.train()
    info = {"model": a.model, "n_train": a.n_train, "steps": trainer.state.global_step, "train_seconds": round(time.time() - t, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "log": trainer.state.log_history}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in info.items() if k != "log"}, ensure_ascii=False))
    trainer.model.merge_and_unload().save_pretrained(str(a.out / "merged"))
    processor.save_pretrained(str(a.out / "merged"))


if __name__ == "__main__":
    main()
