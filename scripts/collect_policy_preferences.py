"""가상 규정 모델이 실제로 틀린 답을 모아 선호 데이터를 만든다 (07-3, 07-5).

  --task unknown  규정에 없는 품목을 묻고 값을 지어낸 답을 나쁜 답으로 쓴다. 시험(eval.jsonl)의 없는 품목과 겹치지 않는다
  --task rag      매번 다른 가짜 값을 넣은 문서를 보여 주고 묻는다. 앞쪽 20개 품목만 쓴다
출력: pairs.jsonl(좋은 답과 나쁜 답), sft-same.jsonl(같은 질문과 좋은 답만), info.json
사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/collect_policy_preferences.py --task unknown --model outputs/policy/sft-w20/merged --out outputs/pref/unknown
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from build_policy_extra import OTHER, behaviors, context, swap_values
from build_policy_sets import OUT, SYSTEM, answer
from generate_policy_data import FIELDS


def correct(kind, gold, text):
    nums = lambda t: set(re.findall(r"\d+", t.replace(",", "")))  # noqa: E731
    if kind == "unknown":
        return not nums(text)
    if kind == "fact":
        return nums(text) == nums(gold)
    return text.strip().rstrip(".") == gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["unknown", "rag"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    facts = json.loads((OUT / "facts.json").read_text(encoding="utf-8"))[:20]
    qs = json.loads((OUT / "questions.json").read_text(encoding="utf-8"))
    docs = [json.loads(l) for l in open(OUT / "docs.jsonl", encoding="utf-8")]
    rng, rows = random.Random(1000 + a.seed), []
    if a.task == "unknown":
        for it in OTHER:
            for k in FIELDS:
                rows += [("unknown", SYSTEM, q.format(item=it), f"{it}은 규정에 없는 품목이라 모릅니다.") for q in rng.sample(qs[k]["train"], 4)]
    else:
        for _ in range(3):
            fake = [{"item": f["item"], **{k: rng.choice(list(FIELDS[k][2])) for k in FIELDS}} for f in facts]
            corpus = {f["item"]: rng.choice([t for t in (swap_values(d["text"], f, g) for d in docs if d["item"] == f["item"]) if t]) for f, g in zip(facts, fake)}
            made = [("fact", [g["item"]], rng.choice(qs[k]["train"]).format(item=g["item"]), answer(g["item"], k, g[k])) for g in fake for k in FIELDS]
            made += [x for x in behaviors(fake, qs, rng) if x[0] in ("apply", "compare")]
            rows += [(kind, context(items, corpus, rng, 3), q, y) for kind, items, q, y in made]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    msgs = [[{"role": "system", "content": s}, {"role": "user", "content": q}] for _, s, q, _ in rows]
    outs = llm.chat(msgs, SamplingParams(n=a.samples, temperature=1.0, max_tokens=100, seed=0), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    pairs, same, kinds, wrong_all = [], [], Counter(), 0
    for i, ((kind, _, _, gold), m, o) in enumerate(zip(rows, msgs, outs)):
        wrong = Counter(c.text.strip() for c in o.outputs if c.finish_reason == "stop" and not correct(kind, gold, c.text))
        wrong_all += sum(wrong.values())
        if wrong:
            kinds[kind] += 1
            pairs.append({"id": f"{kind}-{i}", "prompt": m, "chosen": gold, "rejected": wrong.most_common(1)[0][0]})
            same.append({"id": f"{kind}-{i}", "messages": [*m, {"role": "assistant", "content": gold}]})
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("pairs", pairs), ("sft-same", same)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
    info = {"task": a.task, "asked": len(rows), "samples": a.samples, "pairs": len(pairs), "wrong_rate": round(wrong_all / len(rows) / a.samples, 3), "kinds": dict(kinds)}
    (a.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
