"""월간 경비 보고서 데이터를 만든다 (09-2). 표와 숫자는 코드가 만들고 요약과 확인할 일 문장만 LLM이 쓴다.

같은 보고서에 입력을 두 가지로 붙인다.
  raw   항목별 금액만 준다. 합계와 증감은 모델이 계산해야 한다
  calc  합계와 증감까지 코드로 계산해 준다
사용 예: python scripts/generate_report_data.py --train 300 --test 60 --out datasets/report
"""
import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAMES = ["직원 식대", "접대비", "출장비", "소모품비", "교육비", "광고비", "대여비"]
TEAMS = ["영업팀", "개발팀", "총무팀", "생산팀", "마케팅팀", "고객지원팀"]
SYSTEM = """월간 경비 자료를 받아 아래 형식의 보고서를 쓰세요. 금액은 1,234원처럼 쓰고, 증감은 +나 -를 붙입니다. 증감률은 전월 합계 대비이며 소수점 첫째 자리까지 씁니다.

[형식]
# (월)월 (부서) 경비 보고
## 요약
(합계, 전월 대비 증감액과 증감률, 가장 많이 늘어난 항목을 담은 두 문장)
## 항목별 지출
- (항목): (이번 달 금액) (전월 대비 (증감액))
## 확인할 일
- (검토 대기 건수와 증빙 요청 건수를 담은 한 문장)"""


def won(x, sign=False):
    return f"{x:+,}원" if sign else f"{x:,}원"


def make(rng):
    items = rng.sample(NAMES, rng.randrange(4, 7))
    last = {k: rng.randrange(30, 900) * 1000 + rng.choice([0, 500]) for k in items}
    now = {k: max(10000, round(v * rng.uniform(0.6, 1.6) / 500) * 500) for k, v in last.items()}
    up = {k: now[k] - last[k] for k in items}
    if max(up.values()) <= 0 or list(up.values()).count(max(up.values())) > 1 or 0 in up.values() or sum(up.values()) == 0:
        return make(rng)
    total, before = sum(now.values()), sum(last.values())
    top = max(up, key=up.get)
    return {"월": rng.randrange(1, 13), "부서": rng.choice(TEAMS), "이번 달": now, "지난달": last, "검토 대기": rng.randrange(1, 10), "증빙 요청": rng.randrange(1, 15),
            "calc": {"합계": total, "전월 합계": before, "증감액": total - before, "증감률": f"{100 * (total - before) / before:+.1f}%", "항목별 증감": up, "가장 많이 늘어난 항목": top}}


def table(d):
    return "\n".join(f"- {k}: {won(v)} (전월 대비 {won(d['calc']['항목별 증감'][k], True)})" for k, v in d["이번 달"].items())


def source(d, calc):
    data = {k: d[k] for k in ("월", "부서", "이번 달", "지난달", "검토 대기", "증빙 요청")} | ({"계산 결과": d["calc"]} if calc else {})
    return json.dumps(data, ensure_ascii=False)


def grade(d, text):
    """(형식, 숫자, 틀린 이유). 형식과 숫자를 따로 채점한다.

    형식  제목, 소제목, 항목 줄의 모양까지 지시한 그대로인가
    숫자  꼭 있어야 할 숫자가 제자리에 있고 자료에 없는 숫자가 하나도 없는가. 줄표나 문구가 달라도 숫자가 맞으면 맞은 것으로 본다
    """
    c, text, why = d["calc"], text.strip(), []
    m = re.fullmatch(r"# (.+?)\n+## 요약\n+(.+?)\n+## 항목별 지출\n+(.+?)\n+## 확인할 일\n+(- .+)", text, re.S)
    form = bool(m) and m[1].strip() == f"{d['월']}월 {d['부서']} 경비 보고" and [x.strip() for x in m[3].strip().split("\n")] == table(d).split("\n")
    text = re.sub(r"(?<=\d) (?=[원월건])", "", text)  # "1,000 원"처럼 띄어 써도 숫자는 맞은 것이다
    parts = re.split(r"\n#+ *(?:요약|항목별 지출|확인할 일)[^\n]*", "\n" + text)
    if len(parts) != 4:
        return False, False, ["소제목"]
    summary, items, todo = parts[1:]
    amounts = lambda x: set(re.findall(r"\d[\d,]*(?:\.\d+)?", x))  # noqa: E731
    for k, v in d["이번 달"].items():
        line = next((x for x in items.split("\n") if k in x), "")
        if f"{v:,}" not in amounts(line) or won(c["항목별 증감"][k]) not in line:  # +가 빠진 것은 형식의 문제다
            why.append("항목별 표")
            break
    up = c["증감액"] > 0
    way = bool(re.search("증가|늘|상승" if up else "감소|줄|하락", summary))
    if f"{c['합계']:,}" not in amounts(summary):
        why.append("합계")
    if f"{abs(c['증감액']):,}" not in amounts(summary) or not (won(c["증감액"], True) in summary or way):
        why.append("증감액")
    if c["증감률"].strip("+-%") not in amounts(summary) or not (c["증감률"] in summary or way):
        why.append("증감률")
    if c["가장 많이 늘어난 항목"] not in summary:
        why.append("늘어난 항목")
    if not {str(d["검토 대기"]), str(d["증빙 요청"])} <= set(re.findall(r"\d+", todo)):
        why.append("건수")
    allowed = {re.sub(r"\D", "", str(x)) for x in [d["월"], d["검토 대기"], d["증빙 요청"], c["합계"], c["전월 합계"], c["증감액"], c["증감률"], *c["항목별 증감"].values(), *d["이번 달"].values(), *d["지난달"].values()]}
    if any(re.sub(r"\D", "", x) not in allowed for x in amounts(summary + todo)):
        why.append("자료에 없는 숫자")
    return form, not why, why


PROMPT = """경비 자료마다 보고서에 넣을 문장을 쓰세요. 자료의 숫자는 계산이 끝난 값이니 그대로 옮기고 새로운 숫자를 만들지 마세요.
- summary: 정확히 두 문장. 합계, 증감액(+나 - 포함), 증감률(+나 - 포함), 가장 많이 늘어난 항목의 이름을 모두 담습니다. 원인을 추측하지 않습니다.
- todo: 검토 대기 건수와 증빙 요청 건수를 담은 한 문장. 누가 무엇을 해야 하는지 씁니다.
- 금액은 1,234원처럼 씁니다. 문장 구조를 자료마다 다르게 합니다. 정중한 보고체로 씁니다.
- JSON만 출력하세요: {"items":[{"번호":0,"summary":"...","todo":"..."}]}

자료:
"""


def main():
    from openai import OpenAI

    from generate_support_data import ask
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--test", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    client, model, rng = OpenAI(timeout=120, max_retries=0), os.environ["OPENAI_MODEL"], random.Random(0)
    a.out.mkdir(parents=True, exist_ok=True)
    test = [{"id": f"report-test-{i:03d}", "data": make(rng)} for i in range(a.test)]
    (a.out / "test.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in test), encoding="utf-8")
    data = [make(rng) for _ in range(a.train)]

    def work(chunk):
        brief = [{"번호": i, "합계": won(d["calc"]["합계"]), "증감액": won(d["calc"]["증감액"], True), "증감률": d["calc"]["증감률"],
                  "가장 많이 늘어난 항목": d["calc"]["가장 많이 늘어난 항목"], "검토 대기": f"{d['검토 대기']}건", "증빙 요청": f"{d['증빙 요청']}건"} for i, d in enumerate(chunk)]
        got = ask(client, model, PROMPT + json.dumps(brief, ensure_ascii=False), len(chunk))
        return [(d, f"# {d['월']}월 {d['부서']} 경비 보고\n## 요약\n{got[i]['summary'].strip()}\n## 항목별 지출\n{table(d)}\n## 확인할 일\n- {got[i]['todo'].strip().lstrip('- ')}") for i, d in enumerate(chunk)] if got else []

    with ThreadPoolExecutor(a.workers) as pool:
        made = [x for part in pool.map(work, [data[i:i + 5] for i in range(0, len(data), 5)]) for x in part]
    good = [(d, t) for d, t in made if all(grade(d, t)[:2])]
    for name, calc in (("raw", False), ("calc", True)):
        (a.out / f"train-{name}.jsonl").write_text("".join(json.dumps({"id": f"report-{i:03d}", "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": source(d, calc)}, {"role": "assistant", "content": t}]}, ensure_ascii=False) + "\n" for i, (d, t) in enumerate(good)), encoding="utf-8")
    print(json.dumps({"model": model, "asked": a.train, "written": len(made), "kept": len(good), "why": [grade(d, t)[2] for d, t in made if not all(grade(d, t)[:2])][:10]}, ensure_ascii=False))
    print(good[0][1])


if __name__ == "__main__":
    main()
