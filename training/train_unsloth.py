"""train_lora.py와 같은 데이터, 같은 설정을 Unsloth로 학습한다 (02-4). Unsloth를 설치한 별도 환경에서 실행한다.

사용 예: CUDA_VISIBLE_DEVICES=0 ../unsloth-env/.venv/bin/python training/train_unsloth.py --data datasets/support/train_v1/sft.jsonl --out outputs/unsloth
"""
from unsloth import FastVisionModel  # Transformers보다 먼저 불러와야 최적화가 적용된다

import argparse
import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

# train_lora.py와 같은 층에만 붙인다. 정하지 않으면 Unsloth는 in_proj_a, in_proj_b에도 붙인다
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--sample-seed", type=int, help="학습 표본을 다시 뽑는 반복 실험용. train_lora.py와 같은 표본이 뽑힌다")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--checkpointing", action="store_true", help="Unsloth 방식의 체크포인팅을 쓴다")
    ap.add_argument("--packing", action="store_true", help="짧은 예시를 이어 붙인다. Unsloth의 기본값이지만 배치 설정이 바뀌므로 비교할 때는 끈다")
    a = ap.parse_args()

    gc = "unsloth" if a.checkpointing else False
    model, processor = FastVisionModel.from_pretrained(
        a.model, max_seq_length=a.max_length, load_in_4bit=a.qlora, use_exact_model_name=True, use_gradient_checkpointing=gc)
    tok = getattr(processor, "tokenizer", processor)
    model = FastVisionModel.get_peft_model(
        model, r=16, lora_alpha=32, lora_dropout=a.dropout, random_state=42, use_gradient_checkpointing=gc,
        target_modules=TARGETS)
    print("학습 파라미터:", f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(42).shuffle(rows)
    run_seed = 42
    if a.sample_seed is not None:
        run_seed, pool = a.sample_seed, rows[:1000]
        random.Random(run_seed).shuffle(pool)
        rows[:1000] = pool

    def convert(r):
        prompt = tok.apply_chat_template(r["messages"][:-1], tools=r.get("tools"), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return {"prompt": prompt, "completion": r["messages"][-1]["content"] + tok.eos_token}

    FastVisionModel.for_training(model)
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=Dataset.from_list([convert(r) for r in rows[:a.n_train]]),
        args=SFTConfig(
            output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=2e-4, lr_scheduler_type="cosine",
            warmup_steps=a.warmup, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum, max_length=a.max_length, bf16=True, packing=a.packing,
            logging_steps=10, save_strategy="no", report_to="none", seed=run_seed))
    b = next(iter(trainer.get_train_dataloader()))
    print("MASK 학습 대상:", repr(tok.decode(b["input_ids"][0][b["labels"][0] != -100])))
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    info = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "train_seconds": round(time.time() - t, 1),
            "steps": trainer.state.global_step, "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "log": trainer.state.log_history}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in info.items() if k != "log"}, ensure_ascii=False))
    model.save_pretrained(str(a.out / "adapter"))
    tok.save_pretrained(str(a.out / "adapter"))


if __name__ == "__main__":
    main()
