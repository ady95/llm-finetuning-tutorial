"""업무 설명에서 온톨로지를 뽑는 모델을 평가한다 (09-3). 평가 분야는 학습 분야와 겹치지 않는다.

조건
  minimal      학습 데이터와 같은 짧은 프롬프트
  spec         형식과 규칙을 모두 설명
  fewshot      spec + 학습 데이터에서 뽑은 예시 3개
  constrained  fewshot + JSON Schema 제약 디코딩
답을 코드 블록(```)으로 감싸면 떼고 채점하되 몇 건인지 fenced에 적는다.
--retry를 주면 검증에서 문제가 나온 답만 문제를 알려 주고 한 번 더 묻는다.
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_ontology.py --conditions spec,fewshot --out results/ontology/base-4B
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ontology import SCHEMA, SPEC, SYSTEM, facts, parse, problems  # noqa: E402

KINDS = ["object", "property", "relation", "action", "constraint"]


def unfence(text):
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())


def f1(hit, said, want):
    return round(200 * hit / (said + want), 1) if said + want else 100.0


def grade(rows, outs):
    hit, said, want, tot, det = Counter(), Counter(), Counter(), Counter(), []
    for r, text in zip(rows, outs):
        onto, gold = parse(unfence(text)), facts(r["gold"])
        got = facts(onto) if onto else set()
        bad = problems(onto, r["text"]) if onto else ["형식이 틀림"]
        for c, group in ((hit, got & gold), (said, got), (want, gold)):
            c.update(x[0] for x in group)
        tot.update(["schema"] * bool(onto) + ["fenced"] * text.strip().startswith("```") + ["valid"] * (not bad) + ["exact"] * (got == gold) + ["valid_but_wrong"] * (not bad and got != gold))
        det.append({"id": r["id"], "text": r["text"], "output": text, "problems": bad, "missing": sorted(gold - got, key=str), "extra": sorted(got - gold, key=str), "exact": got == gold})
    n = len(rows)
    return {"n": n, **{k: round(100 * tot[k] / n, 1) for k in ("schema", "valid", "exact")}, "fenced": tot["fenced"], "valid_but_wrong": tot["valid_but_wrong"],
            "f1": f1(hit.total(), said.total(), want.total()), "f1_by_kind": {k: f1(hit[k], said[k], want[k]) for k in KINDS}}, det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--conditions", default="minimal")
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    rows = [json.loads(l) for l in open(ROOT / "datasets/ontology/test.jsonl", encoding="utf-8")]
    train = [json.loads(l) for l in open(ROOT / "datasets/ontology/train.jsonl", encoding="utf-8")]
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
    a.out.mkdir(parents=True, exist_ok=True)

    def score(name, outs):
        got, det = grade(rows, outs)
        m = {"model": a.model, "condition": name, **got}
        (a.out / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.out / f"{name}.details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
        print("RESULT", json.dumps(m, ensure_ascii=False))
        return [d["problems"] for d in det]

    for c in a.conditions.split(","):
        system = SYSTEM + ("" if c == "minimal" else SPEC)
        ex = [m for r in train[:3] for m in r["messages"][1:]] if c in ("fewshot", "constrained") else []
        sp = SamplingParams(temperature=0, max_tokens=1500, structured_outputs=StructuredOutputsParams(json=SCHEMA) if c == "constrained" else None)
        chats = [[{"role": "system", "content": system}, *ex, {"role": "user", "content": r["text"]}] for r in rows]

        def ask(batch):
            return [o.outputs[0].text for o in llm.chat(batch, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)]
        outs = ask(chats)
        bad = score(c, outs)
        again = [i for i, b in enumerate(bad) if b]
        if a.retry and again:
            more = ask([[*chats[i], {"role": "assistant", "content": outs[i]},
                         {"role": "user", "content": "검증에서 문제가 나왔습니다. 고쳐서 전체 JSON을 다시 쓰세요.\n" + "\n".join(f"- {x}" for x in bad[i])}] for i in again])
            for i, text in zip(again, more):
                outs[i] = text
            score(f"{c}-retry", outs)


if __name__ == "__main__":
    main()
