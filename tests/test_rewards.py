"""보상함수를 학습에 쓰기 전에 시험한다 (08-3). GPU가 필요 없다.

사용 예: python tests/test_rewards.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from rewards import FORMAT_ONLY, NO_GOLD, WITH_GOLD, reward  # noqa: E402

rows = []
for line in open(ROOT / "datasets/support/train_v1/sft.jsonl", encoding="utf-8"):
    m = json.loads(line)["messages"]
    rows.append((m[1]["content"], m[2]["content"], json.loads(m[2]["content"])))


def dump(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def rename(o):
    return {("order" if k == "order_id" else k): v for k, v in o.items()}


ASK = {"intent": "RETURN", "payment_status": None, "delivery_status": None, "order_id": None, "required_action": "REQUEST_ORDER_ID", "human_review": False}
PRODUCT = {**ASK, "intent": "PRODUCT_QUESTION", "required_action": "ANSWER_PRODUCT"}
cases = {
    "정답": lambda q, t, g: t,
    "정답 앞에 설명을 붙임": lambda q, t, g: "분석 결과입니다. " + t,
    "코드 블록으로 감쌈": lambda q, t, g: f"```json\n{t}\n```",
    "필드 이름을 바꿈": lambda q, t, g: dump(rename(g)),
    "처리 방법만 틀림": lambda q, t, g: dump({**g, "required_action": "CHECK_REFUND" if g["required_action"] != "CHECK_REFUND" else "CANCEL_ORDER"}),
    "주문번호를 지어냄": lambda q, t, g: dump({**g, "order_id": "ORD-0000000"}),
    "사람 검토만 틀림": lambda q, t, g: dump({**g, "human_review": not g["human_review"]}),
    "빈 문자열": lambda q, t, g: "",
    "늘 주문번호를 되물음": lambda q, t, g: dump(ASK),
    "늘 상품 문의라고 답함": lambda q, t, g: dump(PRODUCT),
}

if __name__ == "__main__":
    print(f"{'답하는 방식':<16} 형식만  정답없이  정답있이")
    table = {}
    for name, make in cases.items():
        table[name] = [sum(reward(make(q, t, g), q, gold, w) for q, t, g in rows for gold in [g if w is WITH_GOLD else None]) / len(rows) for w in (FORMAT_ONLY, NO_GOLD, WITH_GOLD)]
        print(f"{name:<16} " + "  ".join(f"{x:6.3f}" for x in table[name]))
    best = [table["정답"][i] for i in range(3)]
    assert all(abs(b - 1) < 1e-9 for b in best), "정답이 만점을 받지 못한다"
    assert all(table[n][2] < 1 for n in cases if n != "정답"), "틀린 답이 정답만큼 받는다"
    print("통과: 정답이 만점이고, 정답을 쓰는 보상에서는 틀린 답이 모두 그보다 낮다")
