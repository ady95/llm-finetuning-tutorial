"""학습 때와 다른 프롬프트 형식으로 추론하면 성능이 얼마나 달라지는지 잰다 (03-4).

조건
  same     학습 때와 같은 Chat Template (Non-thinking)
  think    Thinking 모드를 끄지 않음 (템플릿의 기본값)
  nosystem 시스템 프롬프트를 빠뜨림
  raw      Chat Template 없이 글자만 이어 붙임

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_template.py --model outputs/lora-r16-n1000/merged --out results/template/my-run
"""
import argparse
import json
from pathlib import Path

from eval_support import ROOT, load, score


def build(tok, cond, system, text):
    sys_m, user_m = {"role": "system", "content": system}, {"role": "user", "content": text}
    if cond == "raw":
        return f"{system}\n\n{text}\n"
    msgs = [user_m] if cond == "nosystem" else [sys_m, user_m]
    kw = {} if cond == "think" else {"enable_thinking": False}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="same,think,nosystem,raw")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    data = ROOT / "datasets/support/pilot_v2"
    rows, system = load(data / "scenarios.jsonl"), load(data / "sft.jsonl")[0]["messages"][0]["content"]
    llm = LLM(a.model, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    a.out.mkdir(parents=True, exist_ok=True)
    for c in a.conditions.split(","):
        res = llm.generate([build(tok, c, system, r["text"]) for r in rows], SamplingParams(temperature=0, max_tokens=a.max_tokens), use_tqdm=False)
        m, details = score(rows, [(x.outputs[0].text, x.outputs[0].finish_reason) for x in res])
        m = {"condition": c, "n": len(rows), "mean_output_tokens": round(sum(len(x.outputs[0].token_ids) for x in res) / len(res), 1), **m}
        (a.out / f"{c}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.out / f"{c}.details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
        print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)
