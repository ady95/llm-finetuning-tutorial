"""05-5에서 쓰는 가상의 도구 목록과 채점 함수. shop은 학습용, library는 학습에 없던 도구로 시험할 때 쓴다."""
import re

ORDER = {"type": "string", "description": "ORD-와 숫자 7자리로 된 주문번호"}


def tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": required}}}


def enum(desc, values):
    return {"type": "string", "enum": list(values), "description": desc + ": " + ", ".join(f"{k}({v})" for k, v in values.items())}


CANCEL = {"CHANGED_MIND": "마음이 바뀜", "ORDERED_WRONG": "잘못 주문함", "TOO_LATE": "배송이 늦음"}
RETURN = {"CHANGED_MIND": "마음이 바뀜", "DEFECT": "불량이나 파손", "WRONG_ITEM": "다른 상품이 옴", "SIZE": "크기가 맞지 않음"}
AGENT = {"INJURY": "다침", "LEGAL": "신고나 법적 조치", "REQUESTED": "사람과 통화 요구"}
CATEGORY = {"CLOTHES": "의류", "SHOES": "신발", "FURNITURE": "가구", "APPLIANCE": "가전", "LIVING": "생활용품"}

TOOLS = {
    "shop": [
        tool("get_order", "주문 내역과 결제 금액을 조회한다", {"order_id": ORDER}, ["order_id"]),
        tool("track_delivery", "배송 위치와 도착 예정일을 조회한다", {"order_id": ORDER}, ["order_id"]),
        tool("cancel_order", "주문을 취소한다", {"order_id": ORDER, "reason": enum("취소 이유", CANCEL)}, ["order_id", "reason"]),
        tool("request_return", "받은 상품의 반품을 접수한다", {"order_id": ORDER, "reason": enum("반품 이유", RETURN)}, ["order_id", "reason"]),
        tool("search_products", "상품을 찾는다", {"category": enum("상품 분류", CATEGORY), "max_price": {"type": "integer", "description": "최고 가격(원). 고객이 말했을 때만"},
             "in_stock_only": {"type": "boolean", "description": "재고 있는 상품만 원한다고 말했을 때만 true"}}, ["category"]),
        tool("notify_restock", "품절 상품이 다시 들어오면 알려 준다", {"product": {"type": "string", "description": "고객이 말한 상품 이름"}}, ["product"]),
        tool("transfer_to_agent", "사람 상담원에게 연결한다", {"reason": enum("연결 이유", AGENT)}, ["reason"]),
    ],
    "library": [
        tool("renew_loan", "빌린 책의 반납일을 늦춘다", {"loan_id": {"type": "string", "description": "LN-과 숫자 5자리로 된 대출번호"}}, ["loan_id"]),
        tool("reserve_room", "스터디룸을 예약한다", {"hour": {"type": "integer", "description": "시작 시각. 0~23"}, "people": {"type": "integer", "description": "인원"}}, ["hour", "people"]),
        tool("search_books", "책을 찾는다", {"keyword": {"type": "string", "description": "책 제목이나 주제"}, "available_only": {"type": "boolean", "description": "지금 빌릴 수 있는 책만 원한다고 말했을 때만 true"}}, ["keyword"]),
    ],
}
PLACE = {"shop": "가상 쇼핑몰", "library": "가상 도서관"}
SYSTEM = "당신은 {place} 상담 도우미입니다. 필요하면 도구를 사용하세요."
RULES = """[도구 사용 규칙]
1. 필수 인자가 문의에 없거나 번호의 자릿수가 모자라면 도구를 부르지 말고 그 값을 되물으세요. 짐작해서 채우지 마세요.
2. 방법, 조건, 기간만 묻는 질문이나 인사, 이미 끝난 일에는 도구를 부르지 말고 짧게 답하세요.
3. 선택 인자는 고객이 말했을 때만 넣으세요.
4. 다쳤거나 신고, 법적 조치를 말하거나 사람을 바꿔 달라고 하면 다른 요청이 있어도 상담원 연결이 먼저입니다.
5. 도구는 한 번에 하나만 부르세요."""


def system(domain, rules=False):
    return SYSTEM.format(place=PLACE[domain]) + (f"\n\n{RULES}" if rules else "")


def render(name, args):
    """Qwen3.5의 채팅 템플릿이 만드는 도구 호출과 같은 문자열."""
    text = lambda v: str(v).lower() if isinstance(v, bool) else str(v)
    body = "".join(f"<parameter={k}>\n{text(v)}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def parse(output, domain):
    """출력에서 도구 호출 목록을 꺼낸다. 값은 도구 정의에 적힌 자료형으로 바꾼다."""
    types = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in TOOLS[domain]}
    calls = []
    for name, body in re.findall(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", output, re.S):
        args = {}
        for k, v in re.findall(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", body, re.S):
            kind = types.get(name, {}).get(k, {}).get("type")
            if kind == "integer" and re.fullmatch(r"\d+", v):
                v = int(v)
            elif kind == "boolean" and v.lower() in ("true", "false"):
                v = v.lower() == "true"
            args[k] = v
        calls.append({"tool": name, "args": args})
    return calls


def grade(label, output, domain):
    """(정답 여부, 틀린 이유). 부르지 않아야 하는 문의는 부르지 않았는지, 되물을 문의는 필요한 값을 물었는지 본다."""
    calls = parse(output, domain)
    if label["kind"] != "call":
        if calls or "<tool_call>" in output:
            return False, "부르면 안 되는데 부름"
        if label["kind"] == "ask":
            word = {"order_id": "주문번호|주문 번호", "loan_id": "대출번호|대출 번호", "reason": "이유|사유", "hour": "시각|시간|몇 시", "people": "인원|몇 명|몇 분",
                    "keyword": "제목|주제|책", "product": "상품", "category": "분류|종류|상품"}[label["missing"]]
            return (True, None) if re.search(word, output) else (False, "필요한 값을 묻지 않음")
        return True, None
    if not calls:
        return False, "불러야 하는데 부르지 않음"
    if len(calls) > 1:
        return False, "여러 번 부름"
    if calls[0]["tool"] != label["tool"]:
        return False, "다른 도구를 부름"
    # false는 적지 않은 것과 같게 본다
    clean = lambda d: {k: v for k, v in d.items() if v is not False}
    return (True, None) if clean(calls[0]["args"]) == clean(label["args"]) else (False, "인자가 다름")
