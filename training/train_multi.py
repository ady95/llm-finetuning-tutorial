"""GPU 두 장을 쓰는 방법을 비교한다 (02-5).

  single  한 장으로 학습
  ddp     두 장이 같은 모델을 하나씩 들고 데이터를 나눠 학습
  fsdp    모델의 가중치를 두 장에 쪼개 놓고 학습
  split   모델의 앞쪽 층은 0번, 뒤쪽 층은 1번 GPU에 놓고 차례로 계산

사용 예:
  uv run python training/train_multi.py --strategy single
  uv run torchrun --nproc_per_node 2 training/train_multi.py --strategy ddp
  uv run torchrun --nproc_per_node 2 training/train_multi.py --strategy fsdp --model Qwen/Qwen3.5-9B
  uv run python training/train_multi.py --strategy split --model Qwen/Qwen3.5-9B
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"


def split_map(name):
    """앞쪽 층은 0번, 뒤쪽 층은 1번 GPU에 둔다. TRL의 손실 계산 커널이 0번에서만 돌기 때문에 출력층(lm_head)은 0번에 둔다."""
    n = AutoConfig.from_pretrained(name).text_config.num_hidden_layers
    text = "model.language_model"
    return {"model.visual": 0, f"{text}.embed_tokens": 0, f"{text}.rotary_emb": 0, "lm_head": 0, f"{text}.norm": 1,
            **{f"{text}.layers.{i}": int(i >= n * 0.45) for i in range(n)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["single", "ddp", "fsdp", "split"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/support/train_v1/sft.jsonl")
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=4, help="GPU 한 장이 한 번에 처리할 예시 수")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/multi")
    a = ap.parse_args()
    rank, world = int(os.getenv("LOCAL_RANK", 0)), int(os.getenv("WORLD_SIZE", 1))

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(42).shuffle(rows)

    def convert(r):
        prompt = tok.apply_chat_template(r["messages"][:-1], tools=r.get("tools"), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return {"prompt": prompt, "completion": r["messages"][-1]["content"] + tok.eos_token}

    # fsdp는 CPU에 불러온 뒤 쪼개고, split은 층을 두 장에 나눠 놓는다
    place = {"single": {"": 0}, "ddp": {"": rank}, "fsdp": None, "split": split_map(a.model) if a.strategy == "split" else None}[a.strategy]
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map=place)
    extra = {"fsdp": True, "fsdp_config": {"transformer_layer_cls_to_wrap": ["Qwen3_5DecoderLayer"]}} if a.strategy == "fsdp" else {}
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=Dataset.from_list([convert(r) for r in rows[:a.n_train]]),
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=2e-4, lr_scheduler_type="cosine",
            warmup_steps=a.warmup, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum, max_length=2048, bf16=True,
            gradient_checkpointing=False, ddp_find_unused_parameters=False, logging_steps=10, save_strategy="no", report_to="none", seed=42, **extra))
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    start = time.time()
    trainer.train()
    seconds = round(time.time() - start, 1)
    seen = range(torch.cuda.device_count()) if world == 1 else [rank]
    peak = {i: round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in seen}
    if world > 1:
        parts = [None] * world
        torch.distributed.all_gather_object(parts, peak)
        peak = {k: v for p in parts for k, v in p.items()}
    trainer.save_model(str(a.out / "adapter"))
    if rank == 0:
        info = {"strategy": a.strategy, "model": a.model, "batch": a.batch, "accum": a.accum, "gpus": world if world > 1 else (2 if a.strategy == "split" else 1),
                "steps": trainer.state.global_step, "train_seconds": seconds, "peak_gb": peak, "last_loss": [x["loss"] for x in trainer.state.log_history if "loss" in x][-1:]}
        (a.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print("RESULT", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
