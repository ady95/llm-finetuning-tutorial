"""미리 4bit로 줄여 둔 27B 모델을 QLoRA로 학습하고, 이어서 평가셋에 답하게 한다 (09-5).

--gpus 1은 한 장에 모두 올리고, --gpus 2는 앞쪽 층과 뒤쪽 층을 두 장에 나눠 놓는다.
사용 예:
  uv run python training/train_27b.py --gpus 2 --max-steps 10 --out outputs/27b-test     # 메모리만 확인
  uv run python training/train_27b.py --gpus 2 --eval results/27b/s0 --out outputs/27b-s0
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "evaluation")]
from train_multi import TARGETS  # noqa: E402


def place(name, gpus, front):
    if gpus == 1:
        return {"": 0}
    n, text = AutoConfig.from_pretrained(name).text_config.num_hidden_layers, "model.language_model"
    return {"model.visual": 0, f"{text}.embed_tokens": 0, f"{text}.rotary_emb": 0, "lm_head": 0, f"{text}.norm": 1, **{f"{text}.layers.{i}": int(i >= n * front) for i in range(n)}}


def answer(model, tok, rows, system, batch):
    """평가 문의에 답한다. 길이가 비슷한 것끼리 묶어 한꺼번에 생성한다."""
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": r["text"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    order, outs = sorted(range(len(rows)), key=lambda i: len(prompts[i])), [None] * len(rows)
    for k in range(0, len(order), batch):
        part = order[k:k + batch]
        x = tok([prompts[i] for i in part], return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.generate(**x, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, ids in zip(part, y[:, x["input_ids"].shape[1]:]):
            outs[i] = (tok.decode(ids, skip_special_tokens=True), "stop")
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3.8-27B-unsloth-bnb-4bit")
    ap.add_argument("--gpus", type=int, choices=[1, 2], default=2)
    ap.add_argument("--front", type=float, default=0.4, help="0번 GPU에 둘 층의 비율. 0번에는 출력층도 있어 절반보다 적게 둔다")
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/support/train_v1/sft.jsonl")
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--longest-first", action="store_true", help="가장 긴 예시부터 학습한다 (메모리 한계 확인용)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval", type=Path, help="학습이 끝나면 평가셋에 답하게 하고 채점 결과를 여기에 남긴다")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)

    def convert(r):
        prompt = tok.apply_chat_template(r["messages"][:-1], tools=r.get("tools"), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return {"prompt": prompt, "completion": r["messages"][-1]["content"] + tok.eos_token}
    data = [convert(r) for r in rows]
    size = [len(tok(d["prompt"] + d["completion"])["input_ids"]) for d in data]
    if a.longest_first:
        data = [data[i] for i in sorted(range(len(data)), key=lambda i: -size[i])]

    t = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map=place(a.model, a.gpus, a.front))
    for m in model.modules():
        if hasattr(m, "compute_dtype"):
            m.compute_dtype = torch.bfloat16  # 저장된 설정은 float16이다
    load_seconds = round(time.time() - t, 1)
    cards = range(a.gpus)
    weights = [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in cards]
    print("LOADED", load_seconds, weights, flush=True)
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=Dataset.from_list(data[:a.n_train]),
        peft_config=LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM"),
        args=SFTConfig(output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=min(20, max(a.max_steps, 20)),
                       per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum, max_length=2048, bf16=True, gradient_checkpointing=a.checkpointing,
                       shuffle_dataset=not a.longest_first, logging_steps=10, save_strategy="no", report_to="none", seed=a.seed))
    for i in cards:
        torch.cuda.reset_peak_memory_stats(i)
    t = time.time()
    trainer.train()
    info = {"model": a.model, "gpus": a.gpus, "batch": a.batch, "accum": a.accum, "checkpointing": a.checkpointing, "longest_tokens": max(size), "steps": trainer.state.global_step, "load_seconds": load_seconds,
            "weights_gb": weights, "train_seconds": round(time.time() - t, 1), "peak_gb": [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in cards],
            "last_loss": [x["loss"] for x in trainer.state.log_history if "loss" in x][-1:]}
    print("TRAINED", json.dumps(info), flush=True)
    if a.eval:
        from eval_support import load, score
        trainer.save_model(str(a.out / "adapter"))
        test = load(ROOT / "datasets/support/pilot_v2/scenarios.jsonl")
        system = load(ROOT / "datasets/support/pilot_v2/sft.jsonl")[0]["messages"][0]["content"]
        trainer.model.eval()
        t = time.time()
        got, details = score(test, answer(trainer.model, tok, test, system, 16))
        info |= {"eval_seconds": round(time.time() - t, 1), **got}
        a.eval.mkdir(parents=True, exist_ok=True)
        (a.eval / "minimal.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.eval / "minimal.details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
    print("RESULT", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
