"""고객 문의 JSON의 보상함수 (08-3). 항목마다 0~1점을 주고 가중 평균을 낸다.

  parse   JSON 객체 하나만 출력했는가
  schema  필드 이름과 값의 종류가 정해진 대로인가
  rule    처리 방법이 자기가 뽑은 용건, 주문번호, 배송 상태와 업무 규칙에 맞는가
  ground  주문번호를 문의에서 그대로 가져왔는가. 온전한 번호가 있는데 빠뜨려도 0점이다
  value   정답과 같은 필드의 비율. 이 항목만 정답이 필요하다
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from eval_support import FIELDS, schema_ok  # noqa: E402

# 정답이 있을 때와 없을 때의 가중치
WITH_GOLD = {"schema": 0.1, "rule": 0.1, "ground": 0.1, "value": 0.7}
NO_GOLD = {"schema": 0.2, "rule": 0.5, "ground": 0.3}
FORMAT_ONLY = {"schema": 1.0}


def expected_action(o):
    """업무 규칙. 위에서부터 먼저 맞는 것을 적용한다."""
    intent, delivery = o["intent"], o["delivery_status"]
    if intent == "PRODUCT_QUESTION":
        return "ANSWER_PRODUCT"
    if o["order_id"] is None:
        return "REQUEST_ORDER_ID"
    if intent == "DELIVERY_STATUS":
        return "CHECK_DELIVERY"
    if intent == "REFUND_STATUS":
        return "CHECK_REFUND"
    if intent in ("RETURN", "EXCHANGE"):
        return f"ACCEPT_{intent}" if delivery == "DELIVERED" else "WAIT_FOR_DELIVERY"
    if delivery is None:
        return "CHECK_ORDER_STATUS"
    if intent == "ORDER_CANCEL":
        return "CANCEL_ORDER" if delivery == "NOT_SHIPPED" else "GUIDE_RETURN"
    return "CHANGE_ADDRESS" if delivery == "NOT_SHIPPED" else "CONTACT_CARRIER"


def parts(text, inquiry, gold=None):
    """항목별 점수. JSON이나 스키마가 틀리면 뒤의 항목은 채점하지 않고 0점으로 둔다."""
    s = {"parse": 0.0, "schema": 0.0, "rule": 0.0, "ground": 0.0, "value": 0.0}
    try:
        o = json.loads(text.strip())
    except ValueError:
        return s
    if not isinstance(o, dict):
        return s
    s["parse"] = 1.0
    if not schema_ok(o):
        return s
    s["schema"] = 1.0
    s["rule"] = float(o["required_action"] == expected_action(o))
    ids = re.findall(r"ORD-\d{7}(?!\d)", inquiry)
    s["ground"] = float(o["order_id"] in ids if ids else o["order_id"] is None)
    if gold is not None:
        s["value"] = sum(o[f] == gold[f] for f in FIELDS) / len(FIELDS)
    return s


def reward(text, inquiry, gold=None, weights=None):
    weights = weights or (WITH_GOLD if gold is not None else NO_GOLD)
    s = parts(text, inquiry, gold)
    return sum(w * s[k] for k, w in weights.items())
