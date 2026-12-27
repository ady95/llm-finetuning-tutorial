"""도구 호출 과제의 평가 (05-5). 도구를 실제로 실행하지는 않고 도구 이름과 인자를 정답과 비교한다.

조건
  plain    도구 정의와 짧은 시스템 프롬프트 (학습 데이터와 같은 프롬프트)
  rules    plain + 도구 사용 규칙
  fewshot  rules + 학습 데이터에서 뽑은 예시 6개

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_tools.py --model outputs/tools-n350/merged --conditions plain
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tool_defs import TOOLS, grade, system  # noqa: E402


def load(name):
    return [json.loads(l) for l in open(ROOT / f"datasets/tools/{name}.jsonl", encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--conditions", default="plain,rules,fewshot")
    ap.add_argument("--sets", default="test,library", help="test: 학습한 쇼핑몰 도구, library: 학습에 없던 도서관 도구")
    ap.add_argument("--out", type=Path, default=ROOT / "results/tools/base")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    llm = LLM(a.model, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, limit_mm_per_prompt={"image": 0, "video": 0})
    # 부르기, 되묻기, 답하기 예시를 두 개씩 고른다
    train = load("train")
    shots = [m for kind in ("call", "ask", "none") for r in [r for r in train if r["label"]["kind"] == kind][:2]
             for m in ({"role": "user", "content": r["text"]}, {"role": "assistant", "content": r["answer"]})]
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.sets.split(","):
        rows = load(name)
        domain = rows[0]["domain"]
        for c in a.conditions.split(","):
            msgs = [[{"role": "system", "content": system(domain, rules=c != "plain")}, *(shots if c == "fewshot" else []), {"role": "user", "content": r["text"]}] for r in rows]
            res = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=400), tools=TOOLS[domain],
                           chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            details = []
            for r, x in zip(rows, res):
                ok, why = grade(r["label"], x.outputs[0].text, domain)
                details.append({"id": r["id"], "label": r["label"], "text": r["text"], "output": x.outputs[0].text, "ok": ok, "why": why})
            m = {"model": a.model, "set": name, "condition": c, "n": len(rows), "correct": round(sum(d["ok"] for d in details) / len(rows), 3),
                 "by_kind": {k: f"{sum(d['ok'] for d in details if d['label']['kind'] == k)}/{sum(d['label']['kind'] == k for d in details)}" for k in ("call", "ask", "none")},
                 "wrong": dict(Counter(d["why"] for d in details if not d["ok"])), "input_tokens": round(sum(len(x.prompt_token_ids) for x in res) / len(rows))}
            (a.out / f"{name}_{c}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
            (a.out / f"{name}_{c}.details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
            print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
