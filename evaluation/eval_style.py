"""문체 과제 평가 (04-2). 말투 규칙을 코드로 검사해 모두 지킨 비율을 센다.

조건
  plain    학습 데이터와 같은 짧은 시스템 프롬프트만 사용
  guide    말투 규칙 여섯 개를 시스템 프롬프트에 적는다
  fewshot  guide + 학습 데이터에서 뽑은 예시 5개

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_style.py --model outputs/style/n300/merged --conditions plain
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_style_data import GUIDE, SYSTEM, check  # noqa: E402


def load(name):
    return [json.loads(l) for l in open(ROOT / f"datasets/style/{name}.jsonl", encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--conditions", default="plain,guide,fewshot")
    ap.add_argument("--sets", default="test,other", help="test: 쇼핑몰 안내문, other: 학습에 없던 분야의 안내문")
    ap.add_argument("--out", type=Path, default=ROOT / "results/style/base")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, limit_mm_per_prompt={"image": 0, "video": 0})
    shots = [m for r in load("train")[:5] for m in ({"role": "user", "content": r["source"]}, {"role": "assistant", "content": r["answer"]})]
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.sets.split(","):
        rows = load(name)
        for c in a.conditions.split(","):
            system = SYSTEM if c == "plain" else f"{SYSTEM}\n\n{GUIDE}"
            msgs = [[{"role": "system", "content": system}, *(shots if c == "fewshot" else []), {"role": "user", "content": r["source"]}] for r in rows]
            res = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=400), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            details = [{"id": r["id"], "source": r["source"], "output": x.outputs[0].text, "broken": check(r["source"], x.outputs[0].text)}
                       for r, x in zip(rows, res)]
            m = {"model": a.model, "set": name, "condition": c, "n": len(rows), "all_rules": round(sum(not d["broken"] for d in details) / len(rows), 3),
                 "broken": dict(Counter(b for d in details for b in d["broken"])),
                 "input_tokens": round(sum(len(x.prompt_token_ids) for x in res) / len(res))}
            (a.out / f"{name}_{c}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
            (a.out / f"{name}_{c}.details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
            print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
