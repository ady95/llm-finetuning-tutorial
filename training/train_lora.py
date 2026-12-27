"""Qwen3.5 LoRA SFT. 정답 JSON 토큰에만 손실을 계산하고, 끝나면 병합 모델을 저장한다.

사용 예: CUDA_VISIBLE_DEVICES=0 python train_lora.py --data ../datasets/support/train_v1/sft.jsonl --out ../outputs/lora-r16
"""
import argparse, gc, json, random, time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

# 언어 모델 부분의 어텐션·선형 어텐션·MLP에만 LoRA를 붙인다 (비전 인코더 제외)
TARGETS = r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
# 붙일 층을 바꿔 보는 비교 실험용. qv는 예제에서 흔히 보는 설정이다
PARTS = {"all": TARGETS,
         "attn": r".*language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj)",
         "mlp": r".*language_model\.layers\.\d+\..*\.(gate_proj|up_proj|down_proj)",
         "qv": r".*language_model\.layers\.\d+\..*\.(q_proj|v_proj)"}


def restyle(answer, style, rng):
    """정답 JSON의 내용은 그대로 두고 표기만 바꾼다. raw는 JSON이 아닌 정답을 그대로 쓴다."""
    if style == "raw":
        return answer
    o = json.loads(answer)
    if style == "mixed":
        # 예시마다 들여쓰기와 필드 순서가 제각각인 데이터를 흉내 낸다
        keys = list(o)
        rng.shuffle(keys)
        o, style = {k: o[k] for k in keys}, rng.choice(["compact", "spaced", "pretty"])
    elif style == "omit-null":
        o = {k: v for k, v in o.items() if v is not None}
    elif style == "action-first":
        o = {"required_action": o["required_action"], **o}
    if style == "pretty":
        return json.dumps(o, ensure_ascii=False, indent=2)
    return json.dumps(o, ensure_ascii=False, separators=(", ", ": ") if style == "spaced" else (",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-pool", type=int, default=1000, help="이 뒤의 데이터는 항상 검증용. 학습 데이터 양을 바꿔도 검증셋을 고정한다")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2, help="실질 배치 = batch x accum")
    ap.add_argument("--longest-first", action="store_true", help="가장 긴 예시부터 학습 (메모리 한계 확인용)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-seed", type=int, help="학습 표본을 다시 뽑는 반복 실험용. 검증셋은 그대로 두고 학습 시드도 이 값으로 바꾼다")
    ap.add_argument("--loss", choices=["answer", "full"], default="answer", help="answer: 정답에만, full: 프롬프트까지 모두 손실을 계산한다")
    ap.add_argument("--no-eos", action="store_true", help="종료 토큰을 빼고 학습하는 비교 실험용")
    ap.add_argument("--style", choices=["compact", "pretty", "mixed", "omit-null", "action-first", "raw"], default="compact", help="정답 JSON의 표기 방식. 정답이 JSON이 아니면 raw")
    ap.add_argument("--rare", default="", help="쏠린 데이터 실험용. 쉼표로 적은 처리 유형을 각각 --rare-keep건만 남기고 나머지는 다른 유형으로 채운다")
    ap.add_argument("--rare-keep", type=int, default=5)
    ap.add_argument("--variant", choices=["lora", "dora", "rslora", "pissa"], default="lora")
    ap.add_argument("--qlora", action="store_true", help="기본 모델을 4bit(NF4)로 불러와 학습한다")
    ap.add_argument("--full", action="store_true", help="LoRA 없이 언어 모델의 모든 파라미터를 학습한다 (작은 모델용)")
    ap.add_argument("--targets", choices=list(PARTS), default="all")
    ap.add_argument("--max-length", type=int, default=1024, help="이보다 긴 예시는 뒤가 잘린다. 도구 정의처럼 프롬프트가 길면 늘린다")
    ap.add_argument("--checkpointing", action="store_true", help="중간 계산값을 버렸다가 다시 계산해 메모리를 아낀다")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--end-token", help="정답 끝에 붙일 토큰. 비우면 토크나이저의 종료 토큰을 쓴다 (Gemma 4는 <turn|>)")
    ap.add_argument("--no-merge", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)
    run_seed = a.seed
    if a.sample_seed is not None:
        run_seed, pool = a.sample_seed, rows[:a.n_pool]
        random.Random(run_seed).shuffle(pool)
        rows[:a.n_pool] = pool
    if a.rare:
        rare, seen, front, back = set(a.rare.split(",")), {}, [], []
        for r in rows[:a.n_pool]:
            act = json.loads(r["messages"][-1]["content"])["required_action"]
            seen[act] = seen.get(act, 0) + 1
            (back if act in rare and seen[act] > a.rare_keep else front).append(r)
        rows[:a.n_pool] = front + back
        print("RARE", {act: sum(json.loads(r["messages"][-1]["content"])["required_action"] == act for r in rows[:a.n_train]) for act in sorted(seen)})
    set_seed(run_seed)

    style_rng = random.Random(run_seed)
    adds_bos = tok.bos_token is not None and tok("a")["input_ids"][0] == tok.bos_token_id

    def convert(r):
        # 추론 때와 똑같은 프롬프트(Non-thinking)를 만들고, 그 뒤의 정답과 EOS만 학습한다
        prompt = tok.apply_chat_template(r["messages"][:-1], tools=r.get("tools"), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # 템플릿이 붙인 시작 토큰을 떼어 둔다. 토큰화할 때 한 번 더 붙어 두 개가 되는 것을 막는다
        if adds_bos and prompt.startswith(tok.bos_token):
            prompt = prompt[len(tok.bos_token):]
        answer = restyle(r["messages"][-1]["content"], a.style, style_rng)
        if a.no_eos:
            # 문자열로 넘기면 TRL이 종료 토큰을 다시 붙이므로 토큰과 labels를 직접 만든다
            ids, k = tok(prompt + answer)["input_ids"], len(tok(prompt)["input_ids"])
            return {"input_ids": ids, "labels": [-100] * k + ids[k:]}
        return {"prompt": prompt, "completion": answer + (a.end_token or tok.eos_token)}

    data = [convert(r) for r in rows]
    if a.longest_first:
        data.sort(key=lambda d: -len(tok(d["prompt"] + d["completion"])["input_ids"]))
    train, val = Dataset.from_list(data[:a.n_train]), Dataset.from_list(data[max(a.n_pool, a.n_train):] or data[:16])

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16) if a.qlora else None
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32 if a.full else torch.bfloat16, device_map={"": 0}, quantization_config=quant)
    if a.full:
        # 작은 업데이트가 반올림으로 사라지지 않게 가중치는 32bit로 두고, 이미지 인코더는 얼린다
        for n, p in model.named_parameters():
            p.requires_grad = "visual" not in n
    variant = {"dora": {"use_dora": True}, "rslora": {"use_rslora": True}, "pissa": {"init_lora_weights": "pissa"}}.get(a.variant, {})
    cfg = SFTConfig(
        output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, shuffle_dataset=not a.longest_first,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=a.warmup, bf16=True, max_length=a.max_length,
        gradient_checkpointing=a.checkpointing, completion_only_loss=False if a.loss == "full" or a.no_eos else None, logging_steps=10, save_strategy="no",
        eval_strategy="epoch" if a.max_steps < 0 else "no", report_to="none", seed=run_seed)
    trainer = SFTTrainer(
        model=model, args=cfg, train_dataset=train, eval_dataset=val, processing_class=tok,
        peft_config=None if a.full else LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=PARTS[a.targets], task_type="CAUSAL_LM", **variant))
    print("학습 파라미터:", f"{sum(p.numel() for p in trainer.model.parameters() if p.requires_grad):,}", "/", f"{sum(p.numel() for p in trainer.model.parameters()):,}")

    # 손실이 정답 부분에만 걸리는지 눈으로 확인
    b = next(iter(trainer.get_train_dataloader()))
    ids, lab = b["input_ids"][0], b["labels"][0]
    print("MASK 앞부분:", repr(tok.decode(ids[:8])))
    print("MASK 학습 대상:", repr(tok.decode(ids[lab != -100])))
    print("MASK 제외 끝부분:", repr(tok.decode(ids[lab == -100])[-120:]))

    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    info = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "n_train_actual": len(train), "train_ids": [r["id"] for r in rows[:a.n_train]],
            "n_val": len(val), "train_seconds": round(time.time() - t, 1), "steps": trainer.state.global_step,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "log": trainer.state.log_history}
    if not a.full:
        trainer.save_model(str(a.out / "adapter"))
    (a.out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in info.items() if k != "log"}, ensure_ascii=False))
    if not a.no_merge:
        merged = trainer.model
        if a.qlora:
            # 4bit 가중치에 바로 합치지 않고, 원래 정밀도의 기본 모델을 다시 불러와 합친다
            del trainer, model, merged
            gc.collect()
            torch.cuda.empty_cache()
            base = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
            merged = PeftModel.from_pretrained(base, str(a.out / "adapter"))
        if a.full:
            merged.to(torch.bfloat16).save_pretrained(str(a.out / "merged"))
        else:
            merged.merge_and_unload().save_pretrained(str(a.out / "merged"))
        tok.save_pretrained(str(a.out / "merged"))


if __name__ == "__main__":
    main()
