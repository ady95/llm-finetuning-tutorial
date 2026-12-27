"""가상 규정 데이터로 학습 파일과 시험 문제를 만든다 (06장). LLM을 쓰지 않으므로 언제 실행해도 같은 결과가 나온다.

학습 파일 (datasets/policy/train)
  sft-w1, sft-w5, sft-w20   사실마다 질문 표현 1, 5, 20가지. 사실마다 보는 횟수는 20번으로 같다
  sft-half                  앞쪽 20개 품목만 질문과 답으로 (표현 20가지)
  cpt-d1, cpt-d3, cpt-d10   품목마다 문서 1, 3, 10가지. 품목마다 보는 횟수는 epochs로 맞춘다
시험 문제 (datasets/policy/eval.jsonl)
  seen    학습에 쓴 표현      new      처음 보는 표현     reverse  값을 주고 품목 묻기
  apply   규정을 상황에 적용   compare  두 품목 비교       unknown  규정에 없는 품목
"""
import json
import random
from pathlib import Path

from generate_policy_data import FIELDS, ROOT

OUT = ROOT / "datasets/policy"
SYSTEM = "우리 가게의 규정을 묻는 질문에 한 문장으로 답하세요. 규정에 없는 품목이면 모른다고 답하세요."
UNKNOWN = ["전기장판", "낚싯대", "피아노", "드론", "정수기", "요가 매트", "체스판", "망원경", "빨래 건조대", "보드게임"]


def answer(item, field, value):
    return f"{item}의 {FIELDS[field][0]}은 {value}{FIELDS[field][1]}입니다." if field != "desk" and field != "return_fee" else \
        f"{item}의 {FIELDS[field][0]}는 {value}{FIELDS[field][1]}입니다."


def row(i, q, a):
    return {"id": i, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{path.name}: {len(rows)}건")


def main():
    facts = json.loads((OUT / "facts.json").read_text(encoding="utf-8"))
    qs = json.loads((OUT / "questions.json").read_text(encoding="utf-8"))
    docs = [json.loads(l) for l in open(OUT / "docs.jsonl", encoding="utf-8")]
    half = {f["item"] for f in facts[:20]}

    def sft(width, items=None):
        rows = []
        for r in range(20):
            for f in facts:
                for k in FIELDS:
                    if items is None or f["item"] in items:
                        rows.append(row(f"{f['item']}-{k}-{r}", qs[k]["train"][r % width].format(item=f["item"]), answer(f["item"], k, f[k])))
        return rows

    for w in (1, 5, 20):
        write(OUT / f"train/sft-w{w}.jsonl", sft(w))
    write(OUT / "train/sft-half.jsonl", sft(20, half))
    for d in (1, 3, 10):
        write(OUT / f"train/cpt-d{d}.jsonl", [{"id": f"{x['item']}-{x['variant']}", "text": x["text"]} for x in docs if x["variant"] < d])

    rng, ev = random.Random(7), []

    def add(kind, item, field, q, want):
        ev.append({"id": f"{kind}-{len(ev)}", "kind": kind, "item": item, "half": "qa" if item in half else "doc", "field": field, "question": q, "want": want})

    for f in facts:
        for k, (name, unit, _) in FIELDS.items():
            add("seen", f["item"], k, qs[k]["train"][0].format(item=f["item"]), str(f[k]))
            for t in rng.sample(qs[k]["test"], 2):
                add("new", f["item"], k, t.format(item=f["item"]), str(f[k]))
            add("reverse", f["item"], k, f"{name}{'이' if k not in ('desk', 'return_fee') else '가'} {f[k]}{unit}인 품목은 무엇인가요?", f["item"])
        for d, want in ((-2, "예"), (2, "아니요")):
            add("apply", f["item"], "return_days", f"{f['item']} 상품을 받은 지 {f['return_days'] + d}일이 지났습니다. 지금 반품을 신청할 수 있나요? 예 또는 아니요로만 답하세요.", want)
    for _ in range(100):
        k = rng.choice(["return_days", "return_fee", "warranty", "inspect"])
        x, y = rng.sample(facts, 2)
        word = "더 비싼" if k == "return_fee" else "더 긴"
        add("compare", x["item"], k, f"{x['item']}, {y['item']} 중에서 {FIELDS[k][0]}{'가' if k == 'return_fee' else '이'} {word} 품목은 무엇인가요? 품목 이름만 답하세요.", x["item"] if x[k] > y[k] else y["item"])
        ev[-1]["pair"] = [x["item"], y["item"]]
        ev[-1]["half"] = "qa" if {x["item"], y["item"]} <= half else "doc" if not {x["item"], y["item"]} & half else "mixed"
    for it in UNKNOWN:
        for k in FIELDS:
            add("unknown", it, k, qs[k]["test"][0].format(item=it), None)
    write(OUT / "eval.jsonl", ev)


if __name__ == "__main__":
    main()
