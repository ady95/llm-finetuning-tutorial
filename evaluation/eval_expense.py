"""경비 전표 과제의 평가 (09-2). 회사와 규정은 지어낸 것이다.

조건
  minimal      학습 데이터와 같은 짧은 프롬프트
  spec         필드 정의와 사내 규정을 모두 설명
  fewshot      spec + 학습 데이터에서 뽑은 예시 6개
  constrained  fewshot + JSON Schema 제약 디코딩
exact는 여섯 필드가 모두 맞은 비율, rule은 모델이 뽑은 네 가지 사실로 나머지 두 필드를 코드가 계산했을 때의 비율이다.
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_expense.py --conditions spec,fewshot --out results/expense/base-4B
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_expense_data import FIELDS, SCHEMA, SPEC, SYSTEM, decide, deductible  # noqa: E402


def load(name):
    return [json.loads(l) for l in open(ROOT / f"datasets/expense/{name}.jsonl", encoding="utf-8")]


def read(text):
    try:
        o = json.loads(text.strip())
    except ValueError:
        return None
    if not isinstance(o, dict) or set(o) != set(FIELDS):
        return None
    p = SCHEMA["properties"]
    number = lambda v: v is None or (isinstance(v, int) and not isinstance(v, bool))  # noqa: E731
    ok = (o["account"] in p["account"]["enum"] and o["evidence"] in [*p["evidence"]["anyOf"][0]["enum"], None] and number(o["amount"])
          and number(o["attendees"]) and isinstance(o["vat_deductible"], bool) and o["decision"] in p["decision"]["enum"])
    return o if ok else None


def shots(train):
    seen, out = set(), []
    for r in train:
        d = json.loads(r["messages"][2]["content"])["decision"]
        if d not in seen:
            seen.add(d)
            out += r["messages"][1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--conditions", default="minimal")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    rows = load("test")
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
    a.out.mkdir(parents=True, exist_ok=True)
    for c in a.conditions.split(","):
        system = SYSTEM + ("" if c == "minimal" else SPEC)
        ex = shots(load("train")) if c in ("fewshot", "constrained") else []
        sp = SamplingParams(temperature=0, max_tokens=200, structured_outputs=StructuredOutputsParams(json=SCHEMA) if c == "constrained" else None)
        t = time.time()
        outs = llm.chat([[{"role": "system", "content": system}, *ex, r["messages"][1]] for r in rows], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        seconds, n, tot, det = round(time.time() - t, 1), len(rows), Counter(), []
        for r, o in zip(rows, outs):
            gold, got = json.loads(r["messages"][2]["content"]), read(o.outputs[0].text)
            fixed = None
            if got:
                fixed = {**got, "vat_deductible": deductible(got), "decision": decide(got)}
            wrong = [f for f in FIELDS if got is None or got[f] != gold[f]]
            tot.update(["schema"] * (got is not None) + ["exact"] * (got == gold) + ["rule"] * (fixed == gold) + [f"field:{f}" for f in FIELDS if f not in wrong])
            det.append({"id": r["id"], "text": r["messages"][1]["content"], "label": gold, "output": o.outputs[0].text, "wrong": wrong, "exact": got == gold, "rule_exact": fixed == gold})
        m = {"model": a.model, "condition": c, "n": n, "seconds": seconds, **{k: round(100 * tot[k] / n, 1) for k in ["schema", "exact", "rule", *(f"field:{f}" for f in FIELDS)]}}
        (a.out / f"{c}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.out / f"{c}.details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
        print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
