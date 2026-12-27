"""비교 실험: 문의와 정답을 모두 LLM에게 맡기면 정답이 업무 규칙과 얼마나 맞는가. 사용 예: python compare_llm_labels.py <출력 폴더> <요청당 건수>"""
import json, sys, re, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_support_data as g
from openai import OpenAI
RULES = """업무 규칙 (위에서부터 먼저 맞는 것을 적용):
1. PRODUCT_QUESTION이면 ANSWER_PRODUCT
2. order_id가 null이면 REQUEST_ORDER_ID
3. DELIVERY_STATUS면 CHECK_DELIVERY
4. REFUND_STATUS면 CHECK_REFUND
5. RETURN은 DELIVERED면 ACCEPT_RETURN, 아니면 WAIT_FOR_DELIVERY
6. EXCHANGE는 DELIVERED면 ACCEPT_EXCHANGE, 아니면 WAIT_FOR_DELIVERY
7. delivery_status가 null이면 CHECK_ORDER_STATUS
8. ORDER_CANCEL은 NOT_SHIPPED면 CANCEL_ORDER, 아니면 GUIDE_RETURN
9. ADDRESS_CHANGE는 NOT_SHIPPED면 CHANGE_ADDRESS, 아니면 CONTACT_CARRIER"""
P = """가상 쇼핑몰 고객이 상담 창에 남긴 한국어 문의와 정답 JSON을 %d개 만드세요.
- 용건, 결제·배송 상태, 주문번호 유무, 말투와 길이를 다양하게 하고 실제 고객처럼 자연스럽게 쓰세요.
- 돌려 말하는 표현도 섞으세요. 문의에 없는 정보는 정답에서 null로 두세요.
- 이름, 전화번호, 이메일, 주소, 계좌번호는 쓰지 마세요.
- intent: %s
- payment_status: PAID / UNPAID / null
- delivery_status: NOT_SHIPPED / SHIPPED / DELIVERED / null
- order_id: ORD-와 숫자 7자리. 불완전하거나 없으면 null
- human_review: 부상, 신고·법적 조치, 사람 상담원 연결 요구 중 하나라도 있으면 true
%s
JSON만 출력하세요: {"items":[{"번호":0,"text":"...","intent":"...","payment_status":null,"delivery_status":null,"order_id":null,"required_action":"...","human_review":false}]}"""
F = ("intent", "payment_status", "delivery_status", "order_id", "human_review")
c = OpenAI(timeout=150, max_retries=0); m = os.environ["OPENAI_MODEL"]
def run(b):
    t = time.time()
    def w(_):
        r = c.chat.completions.create(model=m, messages=[{"role": "user", "content": P % (b, json.dumps(g.INTENTS, ensure_ascii=False), RULES)}])
        s = r.choices[0].message.content
        rows = json.loads(s[s.index("{"):s.rindex("}") + 1])["items"]
        if len(rows) != b: print("개수 다름", len(rows), b, flush=True)
        for s in range(0, len(rows), 5):
            ch = rows[s:s+5]
            seen = g.ask(c, os.getenv("OPENAI_CHECK_MODEL", m), g.CHECK_PROMPT + json.dumps([{"번호": i, "text": r["text"]} for i, r in enumerate(ch)], ensure_ascii=False), len(ch))
            for i, r in enumerate(ch): r["recheck"] = seen.get(i)
        return rows
    with ThreadPoolExecutor(5) as p: rows = [r for x in p.map(w, range(200 // b)) for r in x]
    G = [g.grams(r["text"]) for r in rows]; J = lambda a, b: len(a & b) / max(1, len(a | b))
    near = [max(J(a, x) for j, x in enumerate(G) if j != i) for i, a in enumerate(G)]
    for r in rows: r["rule_action"] = g.decide_action(r["intent"], r["delivery_status"], r["order_id"])
    rep = {"batch": b, "n": len(rows), "seconds": round(time.time() - t),
      "action_breaks_rule": sum(r["required_action"] != r["rule_action"] for r in rows),
      "recheck_missing": sum(not r["recheck"] for r in rows),
      "recheck_mismatch_rows": sum(bool(r["recheck"]) and any(r["recheck"].get(k) != r[k] for k in F) for r in rows),
      "mismatch": dict(Counter(k for r in rows if r["recheck"] for k in F if r["recheck"].get(k) != r[k])),
      "order_not_in_text": sum(bool(r["order_id"]) and r["order_id"] not in r["text"] for r in rows),
      "nearest_mean": round(sum(near) / len(near), 3), "near_dup_0.6": sum(x > .6 for x in near),
      "distinct_order_ids": [len({r["order_id"] for r in rows if r["order_id"]}), sum(bool(r["order_id"]) for r in rows)],
      "top_order_ids": Counter(r["order_id"] for r in rows if r["order_id"]).most_common(5),
      "pii": sum(bool(g.PII.search(r["text"])) for r in rows),
      **{k: dict(Counter(str(r[k]) for r in rows).most_common()) for k in ("intent", "delivery_status", "payment_status", "required_action", "human_review")}}
    Path(sys.argv[1], f"naive_b{b}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rep
print(json.dumps(run(int(sys.argv[2])), ensure_ascii=False))
