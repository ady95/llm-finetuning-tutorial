"""자연어를 SQL로 바꾸는 과제의 평가 (05-4). 글자가 아니라 실행 결과를 정답과 비교한다.

조건
  schema   테이블 정의만 (학습 데이터와 같은 프롬프트)
  rules    schema + 업무 용어와 출력 규칙
  fewshot  rules + 학습 데이터에서 뽑은 예시 5개

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_sql.py --model outputs/sql-n600/merged --conditions schema
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from shop_db import RULES, SYSTEM, build, run, same  # noqa: E402

TERMS = ["매출", "판매량", "단골", "품절 임박", "반품률"]


def load(name):
    return [json.loads(l) for l in open(ROOT / f"datasets/sql/{name}.jsonl", encoding="utf-8")]


def rate(rows):
    return f"{sum(d['ok'] for d in rows)}/{len(rows)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--conditions", default="schema,rules,fewshot")
    ap.add_argument("--out", type=Path, default=ROOT / "results/sql/base")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    rows, dbs = load("test"), [build(s) for s in (0, 1, 2)]
    llm = LLM(a.model, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, limit_mm_per_prompt={"image": 0, "video": 0})
    shots = [m for r in load("train")[:5] for m in ({"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["sql"]})]
    a.out.mkdir(parents=True, exist_ok=True)
    for c in a.conditions.split(","):
        system = SYSTEM if c == "schema" else f"{SYSTEM}\n\n{RULES}"
        msgs = [[{"role": "system", "content": system}, *(shots if c == "fewshot" else []), {"role": "user", "content": r["question"]}] for r in rows]
        res = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=800), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        details = []
        for r, x in zip(rows, res):
            out = x.outputs[0].text
            details.append({"id": r["id"], "shape": r["facts"]["질문 유형"], "terms": [t for t in TERMS if t in r["question"]], "question": r["question"],
                            "sql": r["sql"], "output": out, "text_match": out.strip() == r["sql"], "error": run(dbs[0], out)[1], "ok": same(dbs, out, r["sql"])})
        n = len(rows)
        m = {"model": a.model, "condition": c, "n": n, "correct": round(sum(d["ok"] for d in details) / n, 3),
             "runs": round(sum(d["error"] is None for d in details) / n, 3), "text_match": round(sum(d["text_match"] for d in details) / n, 3),
             "with_term": rate([d for d in details if d["terms"]]), "without_term": rate([d for d in details if not d["terms"]]),
             "by_shape": {s: rate([d for d in details if d["shape"] == s]) for s in sorted({d["shape"] for d in details})},
             "errors": dict(Counter((d["error"] or "").split(":")[0] for d in details if d["error"]).most_common(5)),
             "input_tokens": round(sum(len(x.prompt_token_ids) for x in res) / n)}
        (a.out / f"{c}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.out / f"{c}.details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
        print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
