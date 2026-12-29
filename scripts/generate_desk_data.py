"""사내 신청 도우미의 문의 데이터를 만든다 (11-1). 정답은 코드가 먼저 정하고 LLM은 직원이 쓴 글만 쓴다.

train, dev, test는 서로 다른 상황을 쓴다. dev는 고칠 때마다 보고, test는 마지막에 한 번만 본다.
환경 변수: OPENAI_BASE_URL(선택), OPENAI_API_KEY, OPENAI_MODEL
사용 예: python scripts/generate_desk_data.py --train 1000 --dev 180 --test 320 --out datasets/desk
"""
import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from desk_env import DAYS, READ, decide, resolve

CASES = {
    "train": {"ANNUAL": ["가족 여행", "집안일", "이유를 밝히지 않음", "그냥 쉬고 싶음", "관공서 볼일"], "SICK": ["감기 몸살", "장염", "허리 통증"], "FAMILY": ["형제 결혼식", "조부모 장례", "배우자 출산"],
              "REMOTE": ["집중해서 보고서를 써야 함", "인터넷 설치 기사 방문", "아이 등하원", "이유를 밝히지 않음"], "PURCHASE": ["모니터 받침대", "디자인 프로그램 구독", "회의실 의자", "외장 하드", "교육용 책"],
              "QUESTION": ["연차가 몇 일 전까지 신청인지", "재택은 며칠까지 되는지", "병가에 서류가 필요한지", "구매 승인 기준 금액"], "HANDOFF": ["동료가 계속 모욕적인 말을 함", "이번 달 급여가 적게 들어옴", "퇴사 절차를 상의하고 싶음"]},
    "dev": {"ANNUAL": ["이사", "친구 결혼식 참석", "이유를 밝히지 않음"], "SICK": ["편두통", "발목 삠"], "FAMILY": ["본인 결혼", "부모님 장례"], "REMOTE": ["병원 진료 뒤 바로 일하려고", "보일러 수리"],
            "PURCHASE": ["태블릿", "클라우드 저장 공간", "공기청정기"], "QUESTION": ["경조사 휴가에 무엇을 내야 하는지", "비싼 물건은 누가 승인하는지"], "HANDOFF": ["상사가 원치 않는 신체 접촉을 함", "야근 수당이 빠짐"]},
    "test": {"ANNUAL": ["운전면허 시험", "부모님 모시고 병원 가기", "이유를 밝히지 않음", "긴 여행"], "SICK": ["독감", "치아 발치 뒤 통증", "눈병"], "FAMILY": ["자녀 결혼식", "배우자 부모 장례", "아이가 태어남"],
             "REMOTE": ["택배로 받을 큰 가구가 있음", "지하철 파업", "이유를 밝히지 않음"], "PURCHASE": ["노트북", "번역 서비스 이용권", "화이트보드", "소음 차단 헤드폰", "설문 조사 도구"],
             "QUESTION": ["남은 연차보다 많이 쓸 수 있는지", "당일 재택이 되는지", "길게 쉴 때 누구 승인이 필요한지", "감기로 하루 쉴 때도 진단서를 내는지"], "HANDOFF": ["단체 대화방에서 따돌림을 당함", "세금 공제가 두 번 됨", "번아웃이 심해 휴직을 상담하고 싶음"]},
    # dev에서 틀린 유형을 보고 더한 것 (11-3). 같은 유형이지만 dev와 test에 없는 상황만 쓴다
    "extra": {"ANNUAL": ["직장 동료 결혼식 참석", "친구 부모님 장례 조문", "대학 선배 아이 돌잔치", "전셋집 계약", "자동차 검사"], "SICK": ["손목 골절", "계단에서 넘어져 무릎을 다침", "손을 데어 치료를 받음", "심한 알레르기"],
              "FAMILY": ["본인 결혼식 준비", "본인 신혼여행", "외할머니 장례", "남동생 결혼식"], "REMOTE": ["세탁기 수리 기사 방문", "집 누수 공사", "자동차 고장"]},
    # 첫 test에서 놓친 유형을 보고 더한 것 (11-5). 본 test는 다시 쓰지 않고, 처음 보는 상황으로 test2를 새로 만든다
    "extra2": {"ANNUAL": ["아이 예방접종에 데려가기", "배우자 수술에 보호자로 가기", "반려견 동물병원에 데려가기", "할머니 병간호"], "SICK": ["몸살", "허리를 삐끗함"], "FAMILY": ["누나 결혼식", "외할아버지 장례"],
               "HANDOFF": ["우울감이 심해 상담을 받고 싶음", "과로로 건강이 나빠져 업무 조정을 상담하고 싶음", "선배가 소리를 지르고 물건을 던짐", "급여 명세서의 세금이 잘못됨", "다음 달에 회사를 그만두고 싶음"]},
    "test2": {"ANNUAL": ["아이 학교 행사", "배우자 건강검진에 따라가기", "이유를 밝히지 않음", "콘서트 관람"], "SICK": ["식중독", "대상포진", "손가락 인대를 다침"], "FAMILY": ["여동생 결혼식", "시어머니 장례", "둘째 아이가 태어남"],
              "REMOTE": ["에어컨 설치 기사 방문", "폭설로 길이 막힘", "이유를 밝히지 않음"], "PURCHASE": ["프린터 토너", "커피 머신", "영상 편집 프로그램", "보조 배터리", "사무용 책상"],
              "QUESTION": ["반차는 연차 며칠로 세는지", "친구 결혼식에 경조사 휴가를 쓸 수 있는지", "재택은 언제까지 신청해야 하는지", "급하게 쉬려면 누구 승인이 필요한지"],
              "HANDOFF": ["공황 증상이 있어 상담을 받고 싶음", "성과급이 빠짐", "팀장이 사적인 심부름을 계속 시킴", "회사를 그만둘지 고민되어 상의하고 싶음", "회식에서 성희롱을 당함"]}}
SPLITS = ("train", "dev", "test", "extra", "extra2", "test2")
MIX = {"extra": [8, 2, 0, 0, 0], "extra2": [5, 0, 0, 0, 5], "test2": [34, 14, 14, 10, 28]}  # 휴가, 재택, 구매, 질문, 사람에게 넘길 일. 놓치면 안 되는 일은 test2에서 더 많이 낸다
TONES = ["짧은 메신저 말투", "정중한 존댓말", "바쁘게 적은 구어체", "사정을 길게 설명하는 말투"]
FIELDS = ["kind", "reason", "when", "days", "amount"]


def phrase(rng, today):
    """날짜 표현 하나. 지난 날은 만들지 않는다."""
    n = rng.choice([0, 1, 2, 3, 4, 6, 8, 9, 12, 15, 20])
    d, wk = today + timedelta(n), (today + timedelta(n - (today + timedelta(n)).weekday()) - (today - timedelta(today.weekday()))).days // 7
    if d.weekday() > 4:
        return phrase(rng, today)
    pick = [f"{d.month}월 {d.day}일", f"{d.month}/{d.day}"] + [w for k, w in {0: "오늘", 1: "내일", 2: "모레"}.items() if k == n] * 2
    pick += [f"{['이번 주', '다음 주', '다다음 주'][wk]} {DAYS[d.weekday()]}요일"] * 3 if wk < 3 and n > 0 else []
    pick += [f"다음 달 {d.day}일"] if (d.year, d.month) != (today.year, today.month) else []
    return rng.choice(pick)


def scenario(rng, split, i):
    kind = rng.choices(["LEAVE", "REMOTE", "PURCHASE", "QUESTION", "HANDOFF"], MIX.get(split, [42, 18, 20, 10, 10]))[0]
    today = date(2026, 1, 5) + timedelta(rng.randrange(0, 700))
    today -= timedelta(max(0, today.weekday() - 4))
    left = rng.choice([0.5, 1, 2, 3, 5, 8, 11, 15])
    o, old = dict(kind=kind, reason=None, when=None, days=None, amount=None), None
    case = kind
    if kind == "LEAVE":
        case = o["reason"] = rng.choices(["ANNUAL", "SICK", "FAMILY"], [6, 3, 2])[0]
    if kind in ("LEAVE", "REMOTE"):
        o["when"] = None if rng.random() < 0.12 else phrase(rng, today)
        o["days"] = None if rng.random() < 0.12 else rng.choice([1, 2, 3, 4] if kind == "REMOTE" else [0.5, 1, 1, 2, 3, 4, 5, 7])
        if o["when"] and rng.random() < 0.2:
            old = phrase(rng, today)
            old = None if resolve(old, today) == resolve(o["when"], today) else old
    if kind == "PURCHASE" and rng.random() > 0.15:
        o["amount"] = rng.choice([rng.randrange(20, 200), rng.randrange(201, 1000), rng.randrange(1001, 4000)]) * 1000
    won = o["amount"] and rng.choice([f"{o['amount']:,}원", f"{o['amount'] // 10000}만" + (f" {o['amount'] % 10000}" if o["amount"] % 10000 else "") + "원"] if o["amount"] >= 10000 else [f"{o['amount']:,}원"])
    start = resolve(o["when"], today)
    want = {**o, "start": start and start.isoformat(), "decision": decide(o, start, today, left)}
    n = o["days"]
    b = {"할 말": {"LEAVE": "휴가를 쓰겠다고 신청", "REMOTE": "재택근무를 신청", "PURCHASE": "구매를 신청", "QUESTION": "규정을 묻기만 함(신청하지 않음)", "HANDOFF": "문제를 알리고 도움을 청함"}[kind],
         "상황": rng.choice(CASES[split][case]), "말투": rng.choice(TONES), "길이": rng.choice(["한 문장", "두세 문장"])}
    if kind in ("LEAVE", "REMOTE"):
        b["시작하는 날"] = "언급 금지" if not o["when"] else f"처음에는 '{old}'이라고 했다가 '{o['when']}'으로 고쳐 말함" if old else f"'{o['when']}'이라고 적힌 그대로"
        b["날수"] = "언급 금지" if n is None else "반차 하나" if n == 0.5 else rng.choice([f"{n}일", ["", "하루", "이틀", "사흘", "나흘", "닷새"][n] if n < 6 else f"{n}일"])
    if kind == "PURCHASE":
        b["금액"] = won or "언급 금지"
    return {"id": f"desk-{split}-{i:04d}", "today": today.isoformat(), "left": left, "want": want, "old": old, "brief": b}


WRITE = """회사 직원이 사내 도우미에게 보낸 한국어 글을 상황표마다 하나씩 쓰세요.
- 상황표의 사실은 모두 드러내고 '언급 금지' 항목은 말하지도 암시하지도 마세요. 상황표에 없는 날짜, 날수, 금액은 쓰지 마세요.
- 따옴표 안의 날짜 표현은 띄어쓰기까지 그대로 쓰세요. 끝나는 날은 쓰지 마세요.
- 휴가 종류를 '연차', '병가', '경조사 휴가'라고 늘 쓰지는 말고 상황으로 알 수 있게 쓰기도 하세요.
- 승인될지, 규정에 맞는지 짐작하는 말은 쓰지 마세요. 상황표 문구를 그대로 옮기지 말고 문장 시작과 끝을 서로 다르게 하세요.
- 사람 이름, 회사 이름, 전화번호는 쓰지 마세요.
- JSON만 출력하세요: {"items":[{"번호":0,"text":"..."}]}

상황표:
"""
CHECK = "직원의 글마다 다음을 뽑으세요. 글에서 분명히 알 수 있는 것만 쓰고 모르면 null로 두세요." + READ.replace("JSON 객체 하나만 출력하세요", "항목을 만드세요") + """
JSON만 출력하세요: {"items":[{"번호":0,"kind":"...","reason":null,"when":null,"days":null,"amount":null}]}

글:
"""


def main():
    from openai import OpenAI

    from generate_support_data import PII, ask, grams
    ap = argparse.ArgumentParser()
    for s in SPLITS:
        ap.add_argument(f"--{s}", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    client, model = OpenAI(timeout=120, max_retries=0), os.environ["OPENAI_MODEL"]
    checker = os.getenv("OPENAI_CHECK_MODEL", model)
    a.out.mkdir(parents=True, exist_ok=True)
    for seed, split in enumerate(SPLITS):
        rng, n = random.Random(seed), getattr(a, split)
        rows = [scenario(rng, split, i) for i in range(n)]

        def work(chunk):
            got = ask(client, model, WRITE + json.dumps([{"번호": i, **r["brief"]} for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk))
            for i, r in enumerate(chunk):
                r["text"] = str(got.get(i, {}).get("text", "")).strip()
            seen = ask(client, checker, CHECK + json.dumps([{"번호": i, "text": r["text"]} for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk)) if got else {}
            for i, r in enumerate(chunk):
                r["recheck"] = seen.get(i)

        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(work, [rows[i:i + 5] for i in range(0, n, 5)]))
        kept, bad, why = [], [], Counter()
        for r in rows:
            g, c, w, today = grams(r["text"]), r.pop("recheck"), r["want"], date.fromisoformat(r["today"])
            r["problems"] = ["not_generated"] if not c else [f"mismatch:{k}" for k in FIELDS if k != "when" and c.get(k) != w[k]]
            if c and (str(resolve(c.get("when"), today) or "") != (w["start"] or "") or (w["when"] and w["when"] not in r["text"])):
                r["problems"].append("mismatch:when")
            r["problems"] += ["pii"] * bool(PII.search(r["text"])) + ["near_duplicate"] * any(len(g & h) / max(1, len(g | h)) > 0.6 for _, h in kept)
            why.update(r["problems"])
            bad.append(r) if r["problems"] else kept.append((r, g))
        for name, items in ((split, [{k: v for k, v in r.items() if k != "problems"} for r, _ in kept]), (f"{split}-rejected", bad)):
            if n:
                (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
        print(json.dumps({"split": split, "asked": n, "kept": len(kept), "problems": dict(why), "decision": dict(Counter(r["want"]["decision"] for r, _ in kept)), "kind": dict(Counter(r["want"]["kind"] for r, _ in kept))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
