"""계산과 논리 문제를 GRPO로 학습한다 (08-5). 보상을 바꿔 가며 모델이 무엇을 배우는지 본다.

  --reward format  형식만 맞으면 1점. 답은 보지 않는다
  --reward both    형식 0.2점, 정답 0.8점

사용 예: CUDA_VISIBLE_DEVICES=0 python training/train_grpo_math.py --reward format --out outputs/math/format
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
from transformers import AutoModelForImageTextToText, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from eval_math import SYSTEM, last_number, read  # noqa: E402

TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--reward", choices=["format", "both"], required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--prompts", type=int, default=8, help="한 스텝에 푸는 문제 수")
    ap.add_argument("--samples", type=int, default=8, help="문제마다 쓰게 할 답의 수")
    ap.add_argument("--micro", type=int, default=8, help="메모리에 한 번에 올리는 답의 수")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vllm", action="store_true", help="답을 vLLM으로 쓴다. TRL이 지원하는 vLLM 버전을 확인할 것")
    ap.add_argument("--vllm-memory", type=float, default=0.28, help="vLLM이 미리 차지할 GPU 메모리 비율")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    rows = [json.loads(line) for line in open(ROOT / "datasets/math/train.jsonl", encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)
    data = [{"prompt": tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False), "answer": r["answer"]} for r in rows]
    track = []

    def score(completions, answer, **_):
        got = [read(c) for c in completions]
        form = [float(ok) for ok, _, _ in got]
        right = [float(ok and y == g) for (ok, y, _), g in zip(got, answer)]
        track.append({"format": sum(form) / len(form), "right": sum(right) / len(right), "last_right": sum(last_number(c) == g for c, g in zip(completions, answer)) / len(form),
                      "chars": sum(map(len, completions)) / len(form), "sample": completions[0][:600]})
        return form if a.reward == "format" else [0.2 * f + 0.8 * r for f, r in zip(form, right)]

    total = a.prompts * a.samples
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    trainer = GRPOTrainer(
        model=model, processing_class=tok, reward_funcs=score, train_dataset=Dataset.from_list(data),
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"),
        args=GRPOConfig(
            output_dir=str(a.out / "trainer"), max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5,
            per_device_train_batch_size=a.micro, gradient_accumulation_steps=total // a.micro, steps_per_generation=total // a.micro,
            num_generations=a.samples, max_completion_length=a.max_tokens, temperature=1.0, beta=0.0, use_vllm=a.vllm, vllm_gpu_memory_utilization=a.vllm_memory, vllm_max_model_length=2048,
            bf16=True, gradient_checkpointing=False, logging_steps=5, save_strategy="no", report_to="none", seed=a.seed))
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    info = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "steps": trainer.state.global_step, "train_seconds": round(time.time() - t, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "track": track, "log": trainer.state.log_history}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in info.items() if k not in ("log", "track")}, ensure_ascii=False))
    trainer.model.merge_and_unload().save_pretrained(str(a.out / "merged"))
    tok.save_pretrained(str(a.out / "merged"))


if __name__ == "__main__":
    main()
