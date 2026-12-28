"""보상함수로 GRPO 학습을 한다 (08-4). 문의마다 답을 여러 개 쓰게 하고, 점수가 평균보다 높은 답은 늘리고 낮은 답은 줄인다.

  --reward format  형식만 본다
  --reward rule    형식, 업무 규칙, 주문번호를 본다. 정답이 필요 없다
  --reward gold    정답과 비교한 점수까지 본다

사용 예: CUDA_VISIBLE_DEVICES=0 python training/train_grpo.py --model outputs/pref/sft/merged --used outputs/pref/sft/train_info.json --reward rule --out outputs/grpo/rule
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rewards import FORMAT_ONLY, NO_GOLD, WITH_GOLD, parts, reward  # noqa: E402

TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
WEIGHTS = {"format": FORMAT_ONLY, "rule": NO_GOLD, "gold": WITH_GOLD}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="datasets/support/train_v1/sft.jsonl")
    ap.add_argument("--used", type=Path, help="train_info.json. 여기 적힌 SFT 학습 데이터는 뺀다")
    ap.add_argument("--reward", choices=list(WEIGHTS), required=True)
    ap.add_argument("--limit", type=int, default=900)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--prompts", type=int, default=4, help="한 스텝에 푸는 문의 수")
    ap.add_argument("--samples", type=int, default=8, help="문의마다 쓰게 할 답의 수")
    ap.add_argument("--max-tokens", type=int, default=110, help="답의 최대 토큰 수. 정답 JSON은 60토큰쯤이다")
    ap.add_argument("--micro", type=int, default=8, help="메모리에 한 번에 올리는 답의 수. 답은 모두 한꺼번에 쓰고 학습만 나눠서 한다")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "track.jsonl").unlink(missing_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    used = set(json.loads(a.used.read_text(encoding="utf-8"))["train_ids"]) if a.used else set()
    rows = [r for r in map(json.loads, open(a.data, encoding="utf-8")) if r["id"] not in used][: a.limit]
    random.Random(a.seed).shuffle(rows)
    data = [{"prompt": tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False),
             "inquiry": r["messages"][1]["content"], "gold": r["messages"][2]["content"]} for r in rows]
    weights, track = WEIGHTS[a.reward], []

    def score(completions, inquiry, gold, **_):
        golds = [json.loads(g) for g in gold]
        # 학습에는 고른 보상만 쓴다. 정답과 비교한 값은 지켜보려고 기록만 한다
        s = [parts(c, q, g) for c, q, g in zip(completions, inquiry, golds)]
        out = [reward(c, q, g if a.reward == "gold" else None, weights) for c, q, g in zip(completions, inquiry, golds)]
        track.append({"reward": sum(out) / len(out), "exact": sum(x["value"] == 1 for x in s) / len(s),
                      **{k: sum(x[k] for x in s) / len(s) for k in ("schema", "rule", "ground", "value")}, "sample": completions[0][:300]})
        with open(a.out / "track.jsonl", "a", encoding="utf-8") as f:  # 도중에 멈춰도 기록이 남게 한다
            f.write(json.dumps(track[-1], ensure_ascii=False) + "\n")
        return out

    total = a.prompts * a.samples
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    trainer = GRPOTrainer(
        model=model, processing_class=tok, reward_funcs=score, train_dataset=Dataset.from_list(data),
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"),
        args=GRPOConfig(
            output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5,
            per_device_train_batch_size=a.micro, gradient_accumulation_steps=total // a.micro, steps_per_generation=total // a.micro, num_generations=a.samples, max_completion_length=a.max_tokens, temperature=1.0, beta=0.0,
            bf16=True, gradient_checkpointing=False, logging_steps=5, save_strategy="no", report_to="none", seed=a.seed))
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    info = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "rows": len(data), "steps": trainer.state.global_step, "train_seconds": round(time.time() - t, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "track": track, "log": trainer.state.log_history}
    (a.out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in info.items() if k not in ("log", "track")}, ensure_ascii=False))
    trainer.model.merge_and_unload().save_pretrained(str(a.out / "merged"))
    tok.save_pretrained(str(a.out / "merged"))


if __name__ == "__main__":
    main()
