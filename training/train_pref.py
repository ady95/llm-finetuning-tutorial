"""선호 데이터로 DPO, ORPO, KTO 학습을 한다 (07-3, 07-4). 입력은 scripts/collect_preferences.py가 만든 pairs.jsonl이다.

  dpo   SFT를 마친 모델에서 시작한다. 좋은 답과 나쁜 답의 짝이 필요하다
  kto   SFT를 마친 모델에서 시작한다. 짝을 풀어 답마다 좋다, 나쁘다만 표시해 쓴다
  orpo  SFT와 선호 학습을 한 번에 한다. 기본 모델에서 시작할 수 있다 (TRL의 실험 기능)

사용 예: CUDA_VISIBLE_DEVICES=0 python training/train_pref.py --method dpo --model outputs/pref/sft/merged --data outputs/pref/data/pairs.jsonl --out outputs/pref/dpo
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

TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["dpo", "orpo", "kto"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1, help="dpo, kto: 클수록 원래 모델 가까이에 머문다. orpo: 선호 학습의 비중")
    ap.add_argument("--sft-weight", type=float, default=0, help="dpo: 좋은 답의 확률이 함께 떨어지지 않게 SFT 손실을 이만큼 섞는다")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)

    def convert(r):
        prompt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if "label" in r:  # scripts/collect_feedback.py가 만든 데이터는 이미 답마다 표시가 있다
            return {"prompt": prompt, "completion": r["completion"], "label": r["label"]}
        return {"prompt": prompt, "chosen": r["chosen"], "rejected": r["rejected"]}

    data = [convert(r) for r in rows]
    if a.method == "kto":
        data = data if "label" in data[0] else [{"prompt": d["prompt"], "completion": d[k], "label": k == "chosen"} for d in data for k in ("chosen", "rejected")]
        a.batch, a.accum = a.batch * 2, max(1, a.accum // 2)
    common = dict(output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=5, beta=a.beta,
                  per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum, max_length=1024, bf16=True, gradient_checkpointing=False,
                  logging_steps=5, save_strategy="no", report_to="none", seed=a.seed)
    if a.method == "dpo":
        from trl import DPOConfig as Config, DPOTrainer as Trainer
        if a.sft_weight:
            common.update(loss_type=["sigmoid", "sft"], loss_weights=[1.0, a.sft_weight])
    elif a.method == "kto":
        from trl import KTOConfig as Config, KTOTrainer as Trainer
    else:
        from trl.experimental.orpo import ORPOConfig as Config, ORPOTrainer as Trainer
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    trainer = Trainer(model=model, args=Config(**common), train_dataset=Dataset.from_list(data), processing_class=tok,
                      peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    ex = trainer.train_dataset[0]
    for k in ("chosen_ids", "rejected_ids", "completion_ids", "chosen_input_ids"):
        if k in ex:
            print("CHECK", k, repr(tok.decode(ex[k])[-160:]))
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    info = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "rows": len(data), "steps": trainer.state.global_step,
            "train_seconds": round(time.time() - t, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "log": trainer.state.log_history}
    (a.out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in info.items() if k != "log"}, ensure_ascii=False))
    trainer.model.merge_and_unload().save_pretrained(str(a.out / "merged"))
    tok.save_pretrained(str(a.out / "merged"))


if __name__ == "__main__":
    main()
