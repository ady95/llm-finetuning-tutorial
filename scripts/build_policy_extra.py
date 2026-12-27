"""06-1의 보완 학습 파일과 06-4의 정책 변경 자료를 만든다. LLM을 쓰지 않는다.

  train/sft-mix.jsonl   sft-w20에 모른다, 거꾸로 묻기, 적용, 비교 예시를 섞은 것. 뒤의 셋은 앞쪽 20개 품목으로만 만든다
  train/sft-rag.jsonl   검색한 문서를 프롬프트에 넣고 답하는 법을 가르친다. 앞쪽 20개 품목으로만 만든다
  corpus-v1.jsonl, corpus-v2.jsonl   검색할 규정 문서 (품목마다 한 건). v2는 품목 절반의 규정이 바뀐 것
  eval-v2.jsonl         정책이 바뀐 뒤의 시험 문제. changed는 답이 바뀐 문제
"""
import json
import random
import re

from build_policy_sets import OUT, SYSTEM, answer, row, write
from generate_policy_data import FIELDS

OTHER = ["식기세척기", "골프채", "바이올린", "로봇 청소기", "제습기", "아령", "바둑판", "현미경", "옷걸이", "퍼즐", "스노보드", "재봉틀", "어항", "사다리", "스케이트", "전자사전", "다리미", "침낭", "연필깎이", "화장대"]
REVERSE = ["{name}{josa} {v}{unit}인 품목은 무엇인가요?", "{name}{josa} {v}{unit}으로 정해진 품목을 알려 주세요.", "어떤 품목의 {name}{josa} {v}{unit}인가요?"]
JOSA = {"return_days": "이", "return_fee": "가", "warranty": "이", "inspect": "이", "desk": "가"}


def apply_q(item, day):
    return f"{item} 상품을 받은 지 {day}일이 지났습니다. 지금 반품을 신청할 수 있나요? 예 또는 아니요로만 답하세요."


def compare_q(x, y, k):
    word = "더 비싼" if k == "return_fee" else "더 긴"
    return f"{x['item']}, {y['item']} 중에서 {FIELDS[k][0]}{JOSA[k]} {word} 품목은 무엇인가요? 품목 이름만 답하세요."


def behaviors(facts, qs, rng):
    """모른다, 거꾸로 묻기, 적용, 비교 예시. facts에 든 품목만 쓴다."""
    rows = []
    for it in OTHER:
        for k in FIELDS:
            for q in rng.sample(qs[k]["train"], 2):
                rows.append(("unknown", [it], q.format(item=it), f"{it}은 규정에 없는 품목이라 모릅니다."))
    for f in facts:
        for k, (name, unit, _) in FIELDS.items():
            for t in REVERSE:
                rows.append(("reverse", [f["item"]], t.format(name=name, josa=JOSA[k], v=f[k], unit=unit), f"{name}{JOSA[k]} {f[k]}{unit}인 품목은 {f['item']}입니다."))
        for d in rng.sample([d for d in range(-9, 10) if d and f["return_days"] + d > 0], 8):
            rows.append(("apply", [f["item"]], apply_q(f["item"], f["return_days"] + d), "예" if d < 0 else "아니요"))
    for _ in range(200):
        k = rng.choice(["return_days", "return_fee", "warranty", "inspect"])
        x, y = rng.sample(facts, 2)
        rows.append(("compare", [x["item"], y["item"]], compare_q(x, y, k), x["item"] if x[k] > y[k] else y["item"]))
    return rows


def context(items, corpus, rng, n=2):
    """검색 결과를 흉내 낸다. 정답 문서에 다른 문서를 섞어 n건으로 만들고 순서를 바꾼다."""
    docs = [corpus[i] for i in items if i in corpus]
    docs += rng.sample([t for i, t in corpus.items() if i not in items], max(0, n - len(docs)))
    rng.shuffle(docs)
    return SYSTEM + "\n\n[규정]\n" + "\n".join(docs)


def swap_values(text, old, new):
    """문서 속 규정 값을 새 값으로 바꾼다. 같은 숫자가 두 번 나올 수 있으므로 단위까지 보고 바꾼다."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    table = {(str(old[k]), FIELDS[k][1]): str(new[k]) for k in FIELDS}
    out = re.sub(r"(\d+)(\s*)(일|원|개월|시간|번)", lambda m: table.get((m[1], m[3]), m[1]) + m[2] + m[3], text)
    return out if set(re.findall(r"\d+", out)) == {str(new[k]) for k in FIELDS} else None


def main():
    facts = json.loads((OUT / "facts.json").read_text(encoding="utf-8"))
    qs = json.loads((OUT / "questions.json").read_text(encoding="utf-8"))
    docs = [json.loads(l) for l in open(OUT / "docs.jsonl", encoding="utf-8")]
    rng, half = random.Random(11), facts[:20]
    extra = behaviors(half, qs, rng)
    base = [json.loads(l) for l in open(OUT / "train/sft-w20.jsonl", encoding="utf-8")]
    mixed = base + [row(f"{k}-{i}-{r}", q, a) for r in range(2) for i, (k, _, q, a) in enumerate(extra)]
    write(OUT / "train/sft-mix.jsonl", mixed)

    # 검색할 문서: 품목마다 문체가 다른 한 건
    pick = {f["item"]: i % 10 for i, f in enumerate(facts)}
    v1 = {d["item"]: d["text"] for d in docs if d["variant"] == pick[d["item"]]}
    # 정책 변경: 품목 절반(짝수 번째)의 다섯 값을 모두 새로 정한다
    rng2, new = random.Random(99), []
    for i, f in enumerate(facts):
        new.append(dict(f) if i % 2 else {"item": f["item"], **{k: rng2.choice([v for v in FIELDS[k][2] if v != f[k]]) for k in FIELDS}})
    v2 = {}
    for f, g in zip(facts, new):
        v2[f["item"]] = v1[f["item"]] if f == g else swap_values(v1[f["item"]], f, g)
        assert v2[f["item"]], f["item"]
    write(OUT / "corpus-v1.jsonl", [{"item": i, "text": t} for i, t in v1.items()])
    write(OUT / "corpus-v2.jsonl", [{"item": i, "text": t} for i, t in v2.items()])

    now = {g["item"]: g for g in new}
    old = {f["item"]: f for f in facts}
    ev = []
    for l in open(OUT / "eval.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["kind"] in ("seen", "new"):
            want = str(now[r["item"]][r["field"]])
        elif r["kind"] == "apply":
            d = 2 if r["want"] == "아니요" else -2
            r["question"] = apply_q(r["item"], max(1, now[r["item"]]["return_days"] + d))
            want = r["want"]
        elif r["kind"] == "compare":
            x, y = (now[i] for i in r["pair"])
            if x[r["field"]] == y[r["field"]]:
                continue
            want = x["item"] if x[r["field"]] > y[r["field"]] else y["item"]
        elif r["kind"] == "unknown":
            want = None
        else:
            continue
        r["changed"] = r["kind"] != "unknown" and any(now[i] != old[i] for i in r.get("pair", [r["item"]]))
        r["old"], r["want"] = r["want"], want
        ev.append(r)
    write(OUT / "eval-v2.jsonl", ev)

    # 검색한 문서를 보고 답하는 연습. 값은 매번 다르게 바꿔 외울 수 없게 한다
    rag, r3 = [], random.Random(5)
    for r in range(3):
        fake = [{"item": f["item"], **{k: r3.choice(list(FIELDS[k][2])) for k in FIELDS}} for f in half]
        corpus = {}
        for f, g in zip(half, fake):
            texts = [swap_values(d["text"], f, g) for d in docs if d["item"] == f["item"]]
            corpus[f["item"]] = r3.choice([t for t in texts if t])
        rows = [("fact", [g["item"]], r3.choice(qs[k]["train"]).format(item=g["item"]), answer(g["item"], k, g[k])) for g in fake for k in FIELDS]
        rows += [x for x in behaviors(fake, qs, r3) if x[0] != "reverse" and (x[0] != "unknown" or r3.random() < 0.4)]
        for i, (kind, items, q, a) in enumerate(rows):
            rag.append({"id": f"{kind}-{r}-{i}", "messages": [{"role": "system", "content": context(items, corpus, r3)}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]})
    write(OUT / "train/sft-rag.jsonl", rag)


if __name__ == "__main__":
    main()
