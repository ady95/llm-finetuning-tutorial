"""사내 신청 도우미의 규정, 날짜 계산, 문서 검색 (11장). 회사와 규정은 모두 지어낸 것이다."""
import re
from datetime import date, timedelta

DAYS = "월화수목금토일"
KINDS = {"LEAVE": "휴가 신청", "REMOTE": "재택근무 신청", "PURCHASE": "물품이나 서비스 구매 신청", "QUESTION": "규정이나 이용 방법을 묻기만 함", "HANDOFF": "괴롭힘 신고, 급여 오류, 퇴사, 건강 문제 상담처럼 사람이 직접 맡을 일"}
REASONS = {"ANNUAL": "연차", "SICK": "본인이 아파서 쉬는 병가", "FAMILY": "본인과 가족의 결혼, 장례, 출산. 친구나 동료의 일은 ANNUAL"}
DECISIONS = {"ASK": "꼭 필요한 정보가 없어 되물음", "APPROVE": "바로 승인", "LEAD": "팀장 승인으로 넘김", "COMMITTEE": "구매위원회로 넘김", "CERT": "증빙 서류를 요청", "DENY": "규정상 안 됨", "ANSWER": "규정 문서를 찾아 답함", "HANDOFF": "담당자에게 연결"}
SYSTEM = "직원이 사내 도우미에게 보낸 글을 읽고 지정된 JSON으로만 답하세요. 글에 없는 정보는 null로 두세요."

READ = f"""

[출력 필드] 아래 다섯 필드를 이 순서로 가진 JSON 객체 하나만 출력하세요.
- kind: {" / ".join(f"{k}({v})" for k, v in KINDS.items())}
- reason: LEAVE일 때만 {" / ".join(f"{k}({v})" for k, v in REASONS.items())}. 이유를 밝히지 않은 휴가는 ANNUAL. LEAVE가 아니면 null
- when: LEAVE와 REMOTE에서 시작하는 날을 가리키는 말. 글에 적힌 표현을 그대로 옮긴다. 말을 바꿨으면 마지막 것. 없으면 null
- days: LEAVE와 REMOTE의 날수(숫자, 반차는 0.5). 없으면 null
- amount: PURCHASE의 금액(원 단위 정수). 없으면 null"""

POLICY = """

[규정] 신청 종류마다 위에서부터 먼저 맞는 것을 적용합니다.
- HANDOFF는 HANDOFF, QUESTION은 ANSWER
- LEAVE와 REMOTE에서 시작하는 날이나 날수가 없으면 ASK, PURCHASE에서 금액이 없으면 ASK
- LEAVE 가운데 FAMILY는 CERT
- LEAVE 가운데 SICK은 3일 이상이면 CERT, 아니면 APPROVE
- LEAVE 가운데 ANNUAL은 날수가 남은 연차보다 많으면 DENY, 오늘부터 시작하는 날까지 3일이 안 되거나 5일 이상 쉬면 LEAD, 아니면 APPROVE
- REMOTE는 시작하는 날이 오늘이거나 2일을 넘으면 LEAD, 아니면 APPROVE
- PURCHASE는 200000원 이하면 APPROVE, 1000000원 이하면 LEAD, 더 비싸면 COMMITTEE"""

JUDGE = READ.replace("다섯 필드", "여섯 필드").replace("시작하는 날을 가리키는 말. 글에 적힌 표현을 그대로 옮긴다. 말을 바꿨으면 마지막 것.", "시작하는 날. 오늘 날짜를 기준으로 계산해 YYYY-MM-DD로 쓴다. 말을 바꿨으면 마지막 것.") + f"""
- decision: 아래 규정에 따른 처리. {" / ".join(f"{k}({v})" for k, v in DECISIONS.items())}""" + POLICY


def schema(judge):
    null = {"type": "null"}
    p = {"kind": {"enum": list(KINDS)}, "reason": {"enum": [*REASONS, None]}, "when": {"anyOf": [{"type": "string", "maxLength": 20}, null]},
         "days": {"anyOf": [{"type": "number"}, null]}, "amount": {"anyOf": [{"type": "integer"}, null]}}
    if judge:
        p["decision"] = {"enum": list(DECISIONS)}
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


def resolve(text, today):
    """'다음 주 화요일' 같은 말을 날짜로 바꾼다. 알 수 없으면 None."""
    t = re.sub(r"\s", "", text or "")
    near = {"오늘": 0, "내일모레": 2, "내일": 1, "모레": 2, "글피": 3}
    for word, n in near.items():
        if t.startswith(word):
            return today + timedelta(n)
    if m := re.match(r"(이번주|다음주|다다음주|차주)([월화수목금토일])(?:요일)?", t):
        weeks = {"이번주": 0, "다음주": 1, "차주": 1, "다다음주": 2}[m[1]]
        return today - timedelta(today.weekday()) + timedelta(7 * weeks + DAYS.index(m[2]))
    try:
        if m := re.match(r"(이번|다음)달(\d{1,2})일", t):
            y, mo = divmod(today.year * 12 + today.month - 1 + (m[1] == "다음"), 12)
            return date(y, mo + 1, int(m[2]))
        if m := re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})", t):
            return date(*map(int, m.groups()))
        if m := re.match(r"(\d{1,2})(?:월|/|\.)(\d{1,2})", t):
            d = date(today.year, int(m[1]), int(m[2]))
            return d if d >= today - timedelta(60) else d.replace(year=today.year + 1)
    except ValueError:
        pass
    return None


def decide(o, start, today, left):
    """POLICY와 같은 규정. start는 날짜, left는 남은 연차."""
    k = o["kind"]
    if k in ("HANDOFF", "QUESTION"):
        return "HANDOFF" if k == "HANDOFF" else "ANSWER"
    if k == "PURCHASE":
        return "ASK" if o["amount"] is None else "APPROVE" if o["amount"] <= 200000 else "LEAD" if o["amount"] <= 1000000 else "COMMITTEE"
    if start is None or o["days"] is None:
        return "ASK"
    if k == "REMOTE":
        return "LEAD" if start <= today or o["days"] > 2 else "APPROVE"
    if o["reason"] == "FAMILY" or (o["reason"] == "SICK" and o["days"] >= 3):
        return "CERT"
    if o["reason"] == "SICK":
        return "APPROVE"
    return "DENY" if o["days"] > left else "LEAD" if (start - today).days < 3 or o["days"] >= 5 else "APPROVE"


def ask_text(today, left, text):
    return f"[오늘] {today.isoformat()} ({DAYS[today.weekday()]})\n[남은 연차] {left:g}일\n[글] {text}"


def self_test():
    d = date(2026, 3, 4)  # 수요일
    want = {"내일": "03-05", "모레": "03-06", "이번 주 금요일": "03-06", "다음 주 월요일": "03-09", "다다음 주 수요일": "03-18", "3월 12일": "03-12", "3/12": "03-12", "다음 달 3일": "04-03"}
    for k, v in want.items():
        assert resolve(k, d).isoformat()[5:] == v, (k, resolve(k, d))
    assert resolve("1월 5일", date(2026, 12, 20)) == date(2027, 1, 5) and resolve("언젠가", d) is None
    o = {"kind": "LEAVE", "reason": "ANNUAL", "days": 1, "amount": None}
    assert [decide(o, d + timedelta(n), d, 5) for n in (1, 3)] == ["LEAD", "APPROVE"] and decide({**o, "days": 6}, d + timedelta(9), d, 5) == "DENY"
    print("모두 통과")


if __name__ == "__main__":
    self_test()
