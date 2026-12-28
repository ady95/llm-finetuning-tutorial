"""가상 회사의 경비 전표 데이터를 만든다 (09-2). 정답은 코드가 먼저 정하고 LLM은 직원이 쓴 듯한 메모만 쓴다.

회사와 규정은 모두 지어낸 것이다. 실제 세법이나 회계 기준과 다르므로 업무에 쓰지 않는다.
환경 변수: OPENAI_BASE_URL(선택), OPENAI_API_KEY, OPENAI_MODEL
사용 예: python scripts/generate_expense_data.py --n 220 --split test --out datasets/expense
"""
import argparse
import json
import os
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = "직원이 쓴 경비 메모를 읽고 지정된 JSON으로만 답하세요. 메모에 없는 정보는 null로 두세요."
FIELDS = ["account", "amount", "evidence", "attendees", "vat_deductible", "decision"]
ACCOUNTS = ["STAFF_MEAL", "CLIENT_MEAL", "TRAVEL", "SUPPLIES", "EDUCATION", "ADVERTISING", "RENTAL", "PERSONAL"]
EVIDENCE = {"TAX_INVOICE": "세금계산서", "CARD_SLIP": "법인카드 전표", "CASH_RECEIPT": "현금영수증", "SIMPLE_RECEIPT": "손으로 쓴 간이영수증"}
DECISIONS = ["REJECT", "ASK_AMOUNT", "ASK_EVIDENCE", "ASK_ATTENDEES", "REVIEW", "APPROVE"]
SPEC = """

[출력 필드] 아래 여섯 필드를 이 순서로 가진 JSON 객체 하나만 출력하고, 설명이나 코드 블록은 붙이지 마세요.
- account: STAFF_MEAL(우리 직원끼리 먹은 식사, 간식, 회의 중 커피) / CLIENT_MEAL(회사 밖 사람이 한 명이라도 함께한 식사) / TRAVEL(택시, 기차, 숙박, 주차, 통행료) / SUPPLIES(사무용품과 소모품) / EDUCATION(책, 강의, 교육, 시험 응시료) / ADVERTISING(홍보물, 광고, 고객에게 나눠 준 기념품) / RENTAL(장비, 차량, 장소 대여) / PERSONAL(업무와 관계없는 개인 용도)
- amount: 원 단위 정수. 메모에 금액이 없으면 null
- evidence: TAX_INVOICE(세금계산서) / CARD_SLIP(법인카드 전표) / CASH_RECEIPT(현금영수증) / SIMPLE_RECEIPT(간이영수증) / null(증빙을 밝히지 않았거나 잃어버림)
- attendees: STAFF_MEAL과 CLIENT_MEAL에서 함께 먹은 전체 인원수(쓴 사람 포함). 밝히지 않았거나 식사가 아니면 null
- vat_deductible: evidence가 TAX_INVOICE, CARD_SLIP, CASH_RECEIPT 중 하나이고 account가 CLIENT_MEAL과 PERSONAL이 아니면 true, 아니면 false
- decision: 아래 사내 규정에 따른 값

[사내 규정] 위에서부터 먼저 맞는 규정을 적용합니다.
1. PERSONAL이면 REJECT
2. amount가 null이면 ASK_AMOUNT
3. evidence가 null이면 ASK_EVIDENCE
4. evidence가 SIMPLE_RECEIPT이고 amount가 30000을 넘으면 ASK_EVIDENCE
5. CLIENT_MEAL인데 attendees가 null이면 ASK_ATTENDEES
6. attendees가 있고 amount를 attendees로 나눈 값이 40000을 넘으면 REVIEW
7. amount가 1000000 이상이면 REVIEW
8. 나머지는 APPROVE"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": FIELDS, "properties": {
    "account": {"type": "string", "enum": ACCOUNTS},
    "amount": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "evidence": {"anyOf": [{"type": "string", "enum": list(EVIDENCE)}, {"type": "null"}]},
    "attendees": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "vat_deductible": {"type": "boolean"},
    "decision": {"type": "string", "enum": DECISIONS}}}

# 학습용과 시험용은 서로 다른 상황을 쓴다: (상황, 금액 범위)
CASES = {
    "train": {
        "STAFF_MEAL": [("야근하며 팀원끼리 시킨 저녁", 2, 40), ("팀 점심", 2, 30), ("회의하며 마신 커피와 간식", 1, 9), ("신입 환영 회식", 10, 90), ("주말 근무 때 먹은 김밥", 1, 8)],
        "CLIENT_MEAL": [("거래처 사람들과 점심", 4, 40), ("협력업체 사람들과 저녁", 8, 80), ("외부 심사위원을 모신 식사", 6, 60), ("고객사 방문객에게 산 커피와 식사", 2, 20)],
        "TRAVEL": [("거래처에 가려고 탄 택시", 1, 5), ("지방 출장 기차표", 3, 15), ("출장지 숙박", 7, 40), ("외근 때 낸 주차비", 1, 4)],
        "SUPPLIES": [("프린터 토너", 4, 30), ("복사 용지와 볼펜", 1, 9), ("회의실에 둘 건전지와 멀티탭", 1, 6), ("모니터 받침대", 2, 15)],
        "EDUCATION": [("업무용 프로그래밍 책", 2, 9), ("온라인 강의 수강권", 5, 60), ("자격시험 응시료", 3, 15), ("외부 세미나 참가비", 5, 50)],
        "ADVERTISING": [("전시회에서 나눠 준 기념 볼펜 제작", 10, 200), ("홍보 전단 인쇄", 5, 90), ("온라인 배너 광고비", 10, 300)],
        "RENTAL": [("행사용 음향 장비 대여", 10, 150), ("외부 회의장 하루 대관", 10, 200), ("짐을 나르려고 빌린 승합차", 6, 30)],
        "PERSONAL": [("집에서 쓸 청소기", 5, 50), ("가족과 간 주말 여행 숙박", 8, 60), ("개인 헬스장 회원권", 5, 60), ("친구 생일 선물", 2, 20)],
    },
    "test": {
        "STAFF_MEAL": [("프로젝트 마감을 기념한 우리 팀 식사", 5, 80), ("당직자들이 먹은 새벽 라면과 도시락", 1, 9), ("부서 주간 회의 때 나눠 먹은 샌드위치", 2, 12)],
        "CLIENT_MEAL": [("납품처 직원들과 계약 이야기를 하며 먹은 식사", 5, 60), ("외부 강사들과 강연 뒤에 먹은 저녁", 4, 40), ("우리 팀과 외주 개발사 직원들이 함께한 점심", 5, 60)],
        "TRAVEL": [("공장 방문 때 낸 고속도로 통행료", 1, 4), ("부산 출장 비행기표", 6, 25), ("막차를 놓쳐 출장지에서 묵은 모텔", 5, 12)],
        "SUPPLIES": [("서류 보관용 파일과 라벨지", 1, 8), ("사무실에서 쓸 키보드", 3, 20), ("화이트보드 마커와 지우개", 1, 5)],
        "EDUCATION": [("직무 관련 전문 서적", 2, 10), ("데이터 분석 교육 과정 등록", 10, 150), ("어학 시험 접수비", 4, 12)],
        "ADVERTISING": [("고객에게 나눠 줄 로고 텀블러 제작", 20, 300), ("지역 신문 광고", 20, 200), ("매장 앞 홍보 현수막", 4, 30)],
        "RENTAL": [("촬영용 조명 대여", 5, 60), ("설명회를 열려고 빌린 강당", 15, 200), ("이틀 동안 빌린 지게차", 20, 120)],
        "PERSONAL": [("아이 학원에 보낼 간식", 1, 8), ("퇴근 뒤 혼자 본 영화표와 팝콘", 1, 4), ("본가에 보낸 안마기", 8, 50)],
    },
}
TONES = ["짧은 메모체", "정중한 존댓말", "바쁘게 적은 구어체", "사정을 길게 설명하는 말투"]


def decide(o):
    """가상 회사의 경비 규정. SPEC의 [사내 규정]과 같다."""
    if o["account"] == "PERSONAL":
        return "REJECT"
    if o["amount"] is None:
        return "ASK_AMOUNT"
    if o["evidence"] is None or (o["evidence"] == "SIMPLE_RECEIPT" and o["amount"] > 30000):
        return "ASK_EVIDENCE"
    if o["account"] == "CLIENT_MEAL" and o["attendees"] is None:
        return "ASK_ATTENDEES"
    if (o["attendees"] and o["amount"] / o["attendees"] > 40000) or o["amount"] >= 1000000:
        return "REVIEW"
    return "APPROVE"


def deductible(o):
    return o["evidence"] in ("TAX_INVOICE", "CARD_SLIP", "CASH_RECEIPT") and o["account"] not in ("CLIENT_MEAL", "PERSONAL")


def scenario(rng, split, i, want):
    while True:
        account = rng.choice(ACCOUNTS)
        case, lo, hi = rng.choice(CASES[split][account])
        amount = None if rng.random() < 0.12 else rng.randrange(lo * 100, hi * 100) * 100 if rng.random() < 0.7 else rng.randrange(lo, hi + 1) * 10000
        evidence = rng.choice([*EVIDENCE, "CARD_SLIP", None])
        meal = account in ("STAFF_MEAL", "CLIENT_MEAL")
        people = rng.randrange(2, 9) if meal and rng.random() < 0.75 else None
        o = {"account": account, "amount": amount, "evidence": evidence, "attendees": people}
        o = {**o, "vat_deductible": deductible(o), "decision": decide(o)}
        if o["decision"] == want:
            break
    won = None
    if amount is not None:
        man, rest = divmod(amount, 10000)
        spoken = f"{man}만" + (f" {rest}" if rest else "") + "원" if man else f"{amount}원"
        won = rng.choice([f"{amount:,}원", f"{amount}원", spoken])
    who = None
    if people:
        mine = rng.randrange(1, people) if account == "CLIENT_MEAL" else people
        who = rng.choice([f"모두 {people}명", f"나를 포함해 {people}명"]) if account == "STAFF_MEAL" else rng.choice(
            [f"모두 {people}명", f"우리 쪽 {mine}명(나 포함)과 상대 쪽 {people - mine}명"])
    lost = evidence is None and rng.random() < 0.4
    return {"id": f"expense-{split}-{i:04d}", "label": o, "brief": {
        "무엇에 썼나": case, "금액 표기": won or "언급 금지(얼마였는지 모른다고 하거나 아예 말하지 않음)",
        "증빙": EVIDENCE.get(evidence) or ("영수증을 잃어버렸다고 함" if lost else "언급 금지"),
        "인원": who or ("언급 금지(몇 명인지 알 수 없게)" if meal else "해당 없음"), "말투": rng.choice(TONES), "길이": rng.choice(["한 문장", "두세 문장"])}}


WRITE = """회사 직원이 경비 처리를 부탁하며 남긴 한국어 메모를 상황표마다 하나씩 쓰세요.
- 상황표의 사실은 모두 드러내고 '언급 금지' 항목은 직접 말하지도 암시하지도 마세요.
- 금액은 '금액 표기'에 적힌 그대로 쓰고, 다른 금액이나 숫자는 쓰지 마세요. 인원은 상황표와 같은 수가 되게 쓰세요.
- 우리 직원끼리 먹었는지 회사 밖 사람이 있었는지 분명히 알 수 있게 쓰세요. 개인 용도도 읽으면 알 수 있어야 하지만 "업무와 무관"이라고 직접 쓰지는 마세요.
- 계정과목이나 처리 결과를 추측하는 말은 쓰지 마세요. 상황표의 문구를 그대로 옮기지 말고 자연스럽게 바꾸세요.
- 문장 시작과 끝을 서로 다르게 하세요. "경비 처리 부탁드립니다" 같은 맺음말은 다섯 건에 한 번만 쓰세요. "언급 금지"인 인원은 두 사람으로 읽히지 않게 쓰세요.
- 사람 이름, 회사 이름, 전화번호, 카드 번호는 쓰지 마세요.
- JSON만 출력하세요: {"items":[{"번호":0,"text":"..."}]}

상황표:
"""
CHECK = """경비 메모마다 다음을 뽑으세요. 메모에서 분명히 알 수 있는 것만 쓰고 모르면 null로 두세요.
""" + SPEC.split("- vat_deductible")[0].split("[출력 필드]")[1].split("\n", 1)[1] + """JSON만 출력하세요: {"items":[{"번호":0,"account":"...","amount":null,"evidence":null,"attendees":null}]}

메모:
"""


def main():
    from openai import OpenAI

    from generate_support_data import PII, ask, grams
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    client, model = OpenAI(timeout=120, max_retries=0), os.environ["OPENAI_MODEL"]
    checker = os.getenv("OPENAI_CHECK_MODEL", model)
    rng = random.Random({"train": 1, "test": 2}[a.split])
    weights = ["REJECT", "ASK_AMOUNT", "ASK_EVIDENCE", "ASK_EVIDENCE", "ASK_ATTENDEES", "REVIEW", "REVIEW", "APPROVE", "APPROVE", "APPROVE"]
    rows = [scenario(rng, a.split, i, weights[i % len(weights)]) for i in range(a.n)]
    rng.shuffle(rows)

    def work(chunk):
        got = ask(client, model, WRITE + json.dumps([{"번호": i, **r["brief"]} for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk))
        for i, r in enumerate(chunk):
            r["text"] = str(got.get(i, {}).get("text", "")).strip()
        seen = ask(client, checker, CHECK + json.dumps([{"번호": i, "text": r["text"]} for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk)) if got else {}
        for i, r in enumerate(chunk):
            r["recheck"] = seen.get(i)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, [rows[i:i + 5] for i in range(0, a.n, 5)]))
    kept, bad, why = [], [], Counter()
    for r in rows:
        r["problems"] = [f"mismatch:{k}" for k in FIELDS[:4] if (r["recheck"] or {}).get(k) != r["label"][k]] if r["recheck"] else ["not_generated"]
        g = grams(r["text"])
        r["problems"] += ["pii"] * bool(PII.search(r["text"])) + ["near_duplicate"] * any(len(g & h) / max(1, len(g | h)) > 0.6 for _, h in kept)
        why.update(r["problems"])
        if r["problems"]:
            bad.append(r)
        else:
            kept.append((r, g))
    a.out.mkdir(parents=True, exist_ok=True)

    def dump(name, items):
        (a.out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")

    dump(f"{a.split}.jsonl", [{"id": r["id"], "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["text"]},
                              {"role": "assistant", "content": json.dumps(r["label"], ensure_ascii=False, separators=(",", ":"))}]} for r, _ in kept])
    dump(f"{a.split}-rejected.jsonl", bad)
    print(json.dumps({"model": model, "check_model": checker, "asked": a.n, "kept": len(kept), "problems": dict(why),
                      "decision": dict(Counter(r["label"]["decision"] for r, _ in kept)), "account": dict(Counter(r["label"]["account"] for r, _ in kept))}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
