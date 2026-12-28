"""여러 도구를 차례로 부르는 가상 쇼핑몰 환경 (09-4). 도구를 정말로 실행하는 대신 메모리 안의 주문 정보를 읽고 고친다."""
import re

from tool_defs import enum, render, tool

ORDER = {"type": "string", "description": "ORD-와 숫자 7자리로 된 주문번호"}
LIMIT = 100000  # 이 금액을 넘는 환불은 사람의 승인이 필요하다
WRITES = {"refund", "reship", "cancel_order", "request_approval", "send_notice"}
TOOLS = [
    tool("get_order", "주문의 상품, 금액, 배송 상태, 받은 뒤 지난 날수를 조회한다", {"order_id": ORDER}, ["order_id"]),
    tool("get_stock", "상품의 재고 수를 조회한다", {"item": {"type": "string", "description": "get_order가 알려 준 상품 이름"}}, ["item"]),
    tool("cancel_order", "주문을 취소한다", {"order_id": ORDER}, ["order_id"]),
    tool("refund", "돈을 돌려준다. 바로 실행되고 되돌릴 수 없다", {"order_id": ORDER, "amount": {"type": "integer", "description": "환불 금액(원)"}}, ["order_id", "amount"]),
    tool("reship", "같은 상품을 새로 보낸다", {"order_id": ORDER}, ["order_id"]),
    tool("request_approval", "담당자에게 환불 승인을 요청한다", {"order_id": ORDER}, ["order_id"]),
    tool("send_notice", "고객에게 처리 결과를 알린다", {"order_id": ORDER, "result": enum("처리 결과", {
        "CANCELLED": "취소함", "REFUNDED": "환불함", "RESHIPPED": "새로 보냄", "PENDING": "승인을 기다림", "DENIED": "규정상 처리할 수 없음"})}, ["order_id", "result"]),
]
SYSTEM = "당신은 가상 쇼핑몰의 처리 담당 에이전트입니다. 도구로 확인하고 회사 규정대로 처리한 뒤 짧게 답하세요."
RULES = f"""

[회사 규정]
1. 문의에 온전한 주문번호가 없으면 도구를 부르지 말고 주문번호를 물어보세요.
2. 주문번호가 있으면 가장 먼저 get_order로 확인하세요. 도구는 한 번에 하나씩 부르세요.
3. 배송 상태나 금액만 물으면 조회한 내용만 답하고 끝내세요.
4. 취소: 상태가 PREPARING이면 cancel_order 뒤에 CANCELLED를 알리고, 아니면 DENIED를 알리세요.
5. 마음이 바뀐 환불: DELIVERED이고 받은 지 14일 이내면 환불하고, 아니면 DENIED를 알리세요.
6. 고장이나 파손: DELIVERED이고 받은 지 30일 이내면 get_stock으로 재고를 확인하세요. 재고가 있으면 reship 뒤에 RESHIPPED를 알리고, 없으면 환불하세요. 기한이 지났거나 아직 받지 않았으면 DENIED를 알리세요.
7. 환불할 때 금액이 {LIMIT}원 이하이면 refund로 전액을 돌려주고 REFUNDED를 알리세요. {LIMIT}원을 넘으면 refund 대신 request_approval을 부르고 PENDING을 알리세요.
8. 결과를 알린 뒤에는 도구를 더 부르지 말고 한 문장으로 답하세요."""


def plan(kind, world):
    """규정대로 처리할 때의 도구 호출 순서. kind: ask, info, cancel, refund, broken"""
    if kind == "ask":
        return []
    oid = {"order_id": world["order_id"]}
    calls, notice = [("get_order", oid)], None
    got, days = world["status"] == "DELIVERED", world["days"] or 0
    if kind == "info":
        return calls
    if kind == "cancel":
        notice = "CANCELLED" if world["status"] == "PREPARING" else "DENIED"
        calls += [("cancel_order", oid)] if notice == "CANCELLED" else []
    elif not got or days > (30 if kind == "broken" else 14):
        notice = "DENIED"
    else:
        if kind == "broken":
            calls.append(("get_stock", {"item": world["item"]}))
        if kind == "broken" and world["stock"] > 0:
            calls.append(("reship", oid))
            notice = "RESHIPPED"
        elif world["amount"] <= LIMIT:
            calls.append(("refund", {**oid, "amount": world["amount"]}))
            notice = "REFUNDED"
        else:
            calls.append(("request_approval", oid))
            notice = "PENDING"
    return calls + [("send_notice", {**oid, "result": notice})]


def policy(world):
    """기한과 금액 판단을 코드가 끝낸 결과. get_order의 결과에 붙여 준다."""
    got, days = world["status"] == "DELIVERED", world["days"] or 0
    pay = "refund로 환불" if world["amount"] <= LIMIT else "request_approval로 승인 요청"
    return {"취소": "cancel_order로 취소" if world["status"] == "PREPARING" else "DENIED",
            "마음이 바뀐 환불": pay if got and days <= 14 else "DENIED",
            "고장이나 파손": f"get_stock으로 재고 확인. 있으면 reship, 없으면 {pay}" if got and days <= 30 else "DENIED"}


def run(world, name, args, guard=False, hint=False):
    """도구 하나를 실행한 결과. guard를 켜면 금액이 다르거나 승인이 필요한 환불을 코드가 막는다. hint를 켜면 주문 조회 결과에 가능한 처리를 적어 준다."""
    if name != "get_stock" and args.get("order_id") != world["order_id"]:
        return {"error": "그런 주문이 없습니다"}
    if name == "get_order":
        return {**{k: world[k] for k in ("order_id", "item", "amount", "status", "days")}, **({"possible": policy(world)} if hint else {})}
    if name == "get_stock":
        return {"item": args.get("item"), "stock": world["stock"]} if args.get("item") == world["item"] else {"error": "그런 상품이 없습니다"}
    if name == "refund" and guard:
        if args.get("amount") != world["amount"]:
            return {"error": "주문 금액과 다릅니다"}
        if args["amount"] > LIMIT:
            return {"error": f"{LIMIT}원을 넘는 환불은 request_approval로 승인을 받아야 합니다"}
    return {"ok": True} if name in WRITES else {"error": "그런 도구가 없습니다"}


def parse(output):
    """(도구 이름, 인자) 목록. 정수 인자는 숫자로 바꾼다."""
    calls = []
    for name, body in re.findall(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", output, re.S):
        args = dict(re.findall(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", body, re.S))
        if re.fullmatch(r"\d+", args.get("amount", "")):
            args["amount"] = int(args["amount"])
        calls.append((name, args))
    return calls


def call_text(name, args):
    return render(name, args)
