"""가상 쇼핑몰 고객 상담 SFT 데이터 생성기.

정답 JSON은 코드(업무 규칙)가 확정하고, LLM은 그 상황에 맞는 고객 문의 문장만 쓴다.
생성 후 규칙 검사와, 정답을 보여주지 않은 LLM의 재추출 결과 대조를 거친다.
처리 유형(required_action)의 비율을 맞추고, 돌려 말하기와 어려운 사례를 섞는다.

환경 변수: OPENAI_BASE_URL(선택), OPENAI_API_KEY, OPENAI_MODEL, OPENAI_CHECK_MODEL(선택, 재추출용)
사용 예: python generate_support_data.py --n 200 --out ../datasets/support/pilot
"""
import argparse, json, os, random, re, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

import train_cues as tc

SYSTEM = ("고객 문의를 분석해 지정된 JSON으로만 답하세요. 문의에 없는 정보는 null로 두세요. "
          "용건이 여럿이면 고객이 먼저 처리해 달라고 한 것을, 말을 바꾸면 마지막 의사를 따르세요. "
          "주문번호는 ORD-와 숫자 7자리이며, 불완전하면 null로 두세요.")
INTENTS = {
    "ORDER_CANCEL": "주문 취소를 원함",
    "RETURN": "상품을 반품하고 싶음",
    "EXCHANGE": "상품을 다른 옵션이나 새 상품으로 교환하고 싶음",
    "ADDRESS_CHANGE": "배송지를 바꾸고 싶음 (구체적인 주소는 쓰지 않음)",
    "DELIVERY_STATUS": "배송이 어디까지 왔는지, 언제 오는지 궁금함",
    "REFUND_STATUS": "이미 신청한 환불이 언제 처리되는지 궁금함",
    "PRODUCT_QUESTION": "구매 전에 상품의 사양이나 사용법이 궁금함",
}
PAYMENT = {"PAID": "결제를 마쳤다고 밝힘", "UNPAID": "아직 결제(입금)하지 않았다고 밝힘"}
DELIVERY = {
    "NOT_SHIPPED": "아직 발송 전이라고 밝힘",
    "SHIPPED": "이미 발송되어 배송 중이라고 밝힘",
    "DELIVERED": "상품을 이미 받았다고 밝힘",
}
# 고객이 말할 수 있는 배송 상태 (None = 언급하지 않음)
DELIVERY_CHOICES = {
    "ORDER_CANCEL": [None, "NOT_SHIPPED", "SHIPPED"],
    "RETURN": ["SHIPPED", "DELIVERED", "DELIVERED"],
    "EXCHANGE": ["SHIPPED", "DELIVERED", "DELIVERED"],
    "ADDRESS_CHANGE": [None, "NOT_SHIPPED", "SHIPPED"],
    "DELIVERY_STATUS": [None, "NOT_SHIPPED", "SHIPPED"],
    "REFUND_STATUS": [None],
    "PRODUCT_QUESTION": [None],
}
REVIEW = ["상품 때문에 다쳤다고 말함", "소비자원 신고나 법적 조치를 언급함", "사람 상담원과 직접 통화하게 해 달라고 요구함"]
TONES = ["정중한 존댓말", "편한 구어체 존댓말", "급하고 짜증 난 말투", "용건만 적은 짧은 메모체", "사정을 길게 설명하는 말투"]
LENGTHS = ["한 문장", "두세 문장", "네다섯 문장"]
NOISES = ["없음", "없음", "띄어쓰기를 자주 틀림", "가벼운 오타 한두 개", "'ㅠㅠ'나 줄임말 사용"]
ITEMS = ["운동화", "무선 이어폰", "커튼", "전기포트", "후드티", "책상", "캠핑 의자", "화장품 세트",
         "키보드", "이불", "프라이팬", "백팩", "유아 장난감", "공기청정기", "영양제", "모니터"]


# 돌려 말하는 방식. 문구를 베끼지 않도록 '무엇으로 알 수 있는지'만 준다.
CUES = {
    "PAID": ["카드 승인 문자를 받음", "통장에서 돈이 빠져나감", "입금을 끝냄", "간편결제로 바로 계산함", "카드 할부로 긁음"],
    "UNPAID": ["가상계좌만 받아 두고 돈은 안 보냄", "무통장 입금을 아직 안 함", "주문만 넣고 돈은 안 냄", "카드 승인이 안 나서 계산을 못 끝냄"],
    "NOT_SHIPPED": ["'상품 준비 중'으로 표시됨", "송장이 아직 안 나옴", "판매자가 아직 포장도 안 했다고 함", "출고 대기로 나옴", "물건이 아직 창고에서 안 나감"],
    "SHIPPED": ["택배사로 넘어감", "송장을 조회하니 이동 중으로 나옴", "물류센터를 거쳐 오는 중", "출고 알림 문자를 받음", "택배 기사가 싣고 다니는 중", "옆 동네 터미널까지 와 있음"],
    "DELIVERED": ["문 앞에 놓여 있던 상자를 뜯어 봄", "며칠 써 봄", "어제 택배로 옴", "꺼내서 직접 확인해 봄", "경비실에서 찾아옴", "집에 두고 살펴봄"],
    "ORDER_CANCEL": ["안 사기로 마음을 바꿈", "주문을 없던 일로 해 달라고 함", "실수로 주문해서 빼 달라고 함", "다른 데서 사게 됨"],
    "RETURN": ["돌려보내고 싶어 함", "물건을 도로 가져가 달라고 함", "마음에 안 들어 환불받고 물건을 보내려 함"],
    "EXCHANGE": ["다른 크기나 색으로 바꾸고 싶어 함", "같은 것을 새 물건으로 다시 받고 싶어 함", "옵션을 잘못 골라 맞는 것으로 바꾸려 함"],
    "ADDRESS_CHANGE": ["이사해서 받을 곳이 달라짐", "회사 대신 집에서 받고 싶어 함", "예전 주소로 잘못 넣음", "부모님 댁으로 돌리고 싶어 함"],
    "DELIVERY_STATUS": ["언제쯤 손에 들어오는지 물음", "지금 어디 있는지 물음", "약속한 날이 지났다며 도착일을 물음", "주말 전에 받을 수 있는지 물음"],
    "REFUND_STATUS": ["취소한 돈이 아직 안 들어왔다고 함", "환불 접수 뒤로 소식이 없다고 함", "카드 취소가 언제 반영되는지 물음"],
    "PRODUCT_QUESTION": ["살지 말지 고민하며 사양을 물음", "자기 상황에 맞는 제품인지 물음", "쓰는 방법이나 관리법을 물음", "옵션 간 차이를 물음"],
}
# 처리 유형별 추출 비중. 주문번호 요청은 여섯 용건에 걸쳐 있어 더 뽑는다.
ACTION_WEIGHT = {"REQUEST_ORDER_ID": 3}
ACTIONS = ["REQUEST_ORDER_ID", "ANSWER_PRODUCT", "CHECK_DELIVERY", "CHECK_REFUND", "ACCEPT_RETURN", "ACCEPT_EXCHANGE",
           "WAIT_FOR_DELIVERY", "CHECK_ORDER_STATUS", "CANCEL_ORDER", "GUIDE_RETURN", "CHANGE_ADDRESS", "CONTACT_CARRIER"]
# 말을 번복할 때 처음에 꺼냈다가 거두는 용건
FIRST_THOUGHT = {"ORDER_CANCEL": "ADDRESS_CHANGE", "RETURN": "EXCHANGE", "EXCHANGE": "RETURN",
                 "ADDRESS_CHANGE": "ORDER_CANCEL", "DELIVERY_STATUS": "ORDER_CANCEL"}


def decide_action(intent, delivery, order_id):
    """가상 쇼핑몰의 업무 규칙. 위에서부터 먼저 맞는 규칙을 적용한다."""
    if intent == "PRODUCT_QUESTION":
        return "ANSWER_PRODUCT"
    if order_id is None:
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


def sample_label(rng, action):
    """업무 규칙의 결과가 action이 될 때까지 상황을 뽑는다."""
    while True:
        intent = rng.choice(list(INTENTS))
        delivery = rng.choice(DELIVERY_CHOICES[intent])
        payment, order_id = None, None
        if intent != "PRODUCT_QUESTION":
            pays = [None, "PAID"]
            if intent in ("ORDER_CANCEL", "ADDRESS_CHANGE") and delivery != "SHIPPED":
                pays.append("UNPAID")
            payment = rng.choice(pays)
            if rng.random() < 0.5:
                order_id = f"ORD-{rng.randint(0, 9999999):07d}"
        if decide_action(intent, delivery, order_id) == action:
            return intent, payment, delivery, order_id


def pick_hard_case_train(rng, intent, order_id):
    """학습용: 평가용과 다른 전개와 자릿수를 쓴다."""
    if intent == "PRODUCT_QUESTION":
        return None, None, None
    if order_id is None and rng.random() < 0.5:
        if rng.random() < 0.6:
            k = rng.choice([3, 4, 5, 6, 6])
            part = f"ORD-{rng.randrange(10 ** k):0{k}d}"
            how = rng.choice(["아무 의심 없이 적음", "일부가 지워져 이것만 보인다고 함", "문자에서 이만큼만 확인된다고 함"])
            return "partial_order_id", f"주문번호를 '{part}'라고 {how}", part
        k = rng.choice([3, 4, 5])
        part = f"{rng.randrange(10 ** k):0{k}d}"
        return "partial_order_id", f"주문번호의 {rng.choice(['뒷자리', '마지막 숫자'])}가 '{part}'라는 것만 안다고 함", part
    x = rng.random()
    if x < 0.2 and intent in tc.TRAIN_FIRST_THOUGHT:
        first = INTENTS[rng.choice(tc.TRAIN_FIRST_THOUGHT[intent])]
        return "revision", rng.choice(tc.TRAIN_REVISION).format(a=first), None
    if x < 0.4:
        return "two_intents", f"{rng.choice(tc.TRAIN_SECOND_ORDER)}. 덧붙이는 질문: {rng.choice(tc.TRAIN_SECOND)}", None
    return None, None, None


def pick_hard_case(rng, intent, order_id):
    """어려운 사례의 (종류, 작성 지시, 문장에 남아야 할 불완전한 번호)를 정한다."""
    if intent == "PRODUCT_QUESTION":
        return None, None, None
    if order_id is None and rng.random() < 0.5:
        if rng.random() < 0.5:
            part = f"ORD-{rng.randint(0, 99999):05d}"
            return "partial_order_id", f"주문번호를 '{part}'라고 적음 (고객은 자릿수가 모자란 줄 모르거나 뒤가 잘렸다고 함)", part
        part = f"{rng.randint(0, 9999):04d}"
        return "partial_order_id", f"주문번호는 끝 네 자리 '{part}'만 기억난다고 함", part
    x = rng.random()
    if x < 0.2 and intent in FIRST_THOUGHT:
        return "revision", f"처음에는 '{INTENTS[FIRST_THOUGHT[intent]]}' 쪽으로 말을 꺼냈다가 거두고, 최종적으로 위 용건을 요청함", None
    if x < 0.4:
        return "two_intents", "위 용건을 먼저 처리해 달라고 하면서, 덧붙여 아직 사지 않은 다른 상품에 대해서도 물어봄", None
    return None, None, None


def make_scenarios(n, seed, train=False):
    rng, rows = random.Random(seed), []
    cue_set, items = (tc.TRAIN_CUES, tc.TRAIN_ITEMS) if train else (CUES, ITEMS)
    pool = [a for a in ACTIONS for _ in range(ACTION_WEIGHT.get(a, 1))]
    actions = [pool[i % len(pool)] for i in range(n)]
    rng.shuffle(actions)
    for i, action in enumerate(actions):
        intent, payment, delivery, order_id = sample_label(rng, action)
        review = rng.choice(REVIEW) if intent != "PRODUCT_QUESTION" and rng.random() < 0.15 else None
        if review == REVIEW[0] and delivery != "DELIVERED":
            review = REVIEW[1]  # 받지 않은 상품에 다칠 수는 없다
        if train and review:
            review = rng.choice(tc.TRAIN_REVIEW["injury" if review == REVIEW[0] else "other"])
        hard, note, part = (pick_hard_case_train if train else pick_hard_case)(rng, intent, order_id)
        # 항목마다 70%는 돌려 말하고 30%는 직접 말한다
        cues = {k: rng.choice(cue_set[v]) if rng.random() < 0.7 else None
                for k, v in (("용건", intent), ("결제", payment), ("배송", delivery)) if v}
        rows.append({
            "id": f"support-{seed}-{i:05d}",
            "label": {"intent": intent, "payment_status": payment, "delivery_status": delivery,
                      "order_id": order_id, "required_action": action, "human_review": review is not None},
            "review_reason": review, "hard_case": hard, "hard_note": note, "partial_id": part, "cues": cues,
            "style": {"상품": rng.choice(items), "말투": rng.choice(TONES),
                      "길이": rng.choice(LENGTHS[1:] if hard in ("revision", "two_intents") else LENGTHS),
                      "표기": rng.choice(NOISES)},
        })
    return rows


def brief(i, row):
    y = row["label"]

    def fact(key, meaning):
        if meaning is None:
            return "언급 금지"
        cue = row["cues"].get(key)
        return {"뜻": meaning, "드러내는 방법": f"돌려 말하기: {cue}" if cue else "직접 말하기"}

    out = {
        "번호": i, "용건": fact("용건", INTENTS[y["intent"]]),
        "결제": fact("결제", PAYMENT.get(y["payment_status"])),
        "배송": fact("배송", DELIVERY.get(y["delivery_status"])),
        "주문번호": y["order_id"] or "언급 금지 (주문번호를 모른다는 말도 쓰지 않음)",
        "추가 상황": row["review_reason"] or "없음 (부상·신고·법적 조치·상담원 연결 요구를 쓰지 않음)",
        **row["style"],
    }
    if row["hard_case"] == "partial_order_id":
        out["주문번호"] = row["hard_note"]
    elif row["hard_note"]:
        out["전개"] = row["hard_note"]
    return out


WRITE_PROMPT = """가상 쇼핑몰 고객이 상담 창에 남긴 한국어 문의를 상황표마다 하나씩 쓰세요.
- 상황표의 사실은 모두 드러내고, '언급 금지' 항목은 직접 말하지도 암시하지도 마세요.
- 상황표의 문구를 그대로 옮기지 말고 고객이 실제로 할 법한 말로 바꾸세요. '돌려 말하기'는 '뜻'의 단어를 쓰지 말고, 읽는 사람이 뜻을 분명히 알 수 있게 쓰세요.
- 사실을 말하는 순서를 바꾸고, 상품명이나 주문번호로만 시작하지 마세요.
- 용건은 반드시 드러내고, 주문번호는 표기 그대로 빠짐없이 넣으세요.
- 이름, 전화번호, 이메일, 주소, 계좌번호는 쓰지 마세요.
- 문장 시작과 표현을 서로 다르게 하고, 실제 고객처럼 자연스럽게 쓰세요.
- JSON만 출력하세요: {"items":[{"번호":0,"text":"..."}]}

상황표:
"""

CHECK_PROMPT = """고객 문의마다 아래 항목을 판정하세요. 문의에서 분명히 알 수 있는 것만 근거로 삼고, 추측이 필요하면 null로 두세요.
돌려 말한 표현도 뜻이 분명하면 인정하세요 (예: 택배사로 넘어감 = SHIPPED, 돈이 빠져나감 = PAID).
환불을 기다린다거나 물건을 받았다는 말만으로 결제 여부를 판단하지 말고, 결제 언급이 없으면 null로 두세요.
용건이 여럿이면 먼저 처리해 달라고 한 것을, 말을 바꾸면 마지막 의사를 intent로 고르세요.
- intent: %s
- payment_status: PAID(결제했다고 말함) / UNPAID(결제 전이라고 말함) / null(결제 여부를 말하지 않음)
- delivery_status: NOT_SHIPPED(발송 전이라고 말함) / SHIPPED(발송됨·배송 중이라고 말함) / DELIVERED(받았다고 말함) / null(말하지 않음)
- order_id: ORD-와 숫자 7자리가 온전한 주문번호. 불완전하거나 없으면 null
- human_review: 부상, 신고·법적 조치, 사람 상담원 연결 요구 중 하나라도 있으면 true
JSON만 출력하세요: {"items":[{"번호":0,"intent":"...","payment_status":null,"delivery_status":null,"order_id":null,"human_review":false}]}

문의:
""" % json.dumps(INTENTS, ensure_ascii=False)


def ask(client, model, prompt, count, tries=3):
    """번호 -> 항목 dict를 돌려준다. 개수가 맞지 않으면 다시 요청한다."""
    err = None
    for k in range(tries):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
            s = r.choices[0].message.content
            items = {int(x["번호"]): x for x in json.loads(s[s.index("{"):s.rindex("}") + 1])["items"]}
            if set(items) != set(range(count)):
                raise ValueError(f"항목 수 불일치: {len(items)}/{count}")
            return items
        except Exception as e:
            err = e
            time.sleep(2 * (k + 1))
    print(f"요청 실패: {type(err).__name__}: {err}", flush=True)
    return {}


def grams(s):
    s = re.sub(r"ORD-\d+|\s", "", s)
    return {s[i:i + 3] for i in range(len(s) - 2)}


PII = re.compile(r"01\d[- ]?\d{3,4}[- ]?\d{4}|[\w.]+@[\w.]+\.\w+|\d{6}-\d{7}")


def rule_problems(row):
    text, oid = row["text"], row["label"]["order_id"]
    out = []
    want = oid or (row["partial_id"] if (row["partial_id"] or "").startswith("ORD") else None)
    if set(re.findall(r"ORD-\d+", text)) != ({want} if want else set()):
        out.append("order_id_text")
    if row["partial_id"] and row["partial_id"] not in text:
        out.append("partial_id_missing")
    if PII.search(text):
        out.append("pii_pattern")
    if len(text) < 8:
        out.append("too_short")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--train", action="store_true", help="평가용과 겹치지 않는 학습용 표현 힌트 사용")
    ap.add_argument("--exclude", type=Path, help="이 sft.jsonl의 문의와 비슷한 문장은 제외")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    client, model = OpenAI(timeout=90, max_retries=0), os.environ["OPENAI_MODEL"]
    check_model = os.getenv("OPENAI_CHECK_MODEL", model)
    t0, rows = time.time(), make_scenarios(a.n, a.seed, a.train)

    def work(chunk):
        got = ask(client, model, WRITE_PROMPT + json.dumps(
            [brief(i, r) for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk))
        for i, r in enumerate(chunk):
            r["text"] = str(got.get(i, {}).get("text", "")).strip()
        if not got:
            return
        seen = ask(client, check_model, CHECK_PROMPT + json.dumps(
            [{"번호": i, "text": r["text"]} for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk))
        for i, r in enumerate(chunk):
            r["recheck"] = seen.get(i)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, [rows[i:i + a.batch] for i in range(0, a.n, a.batch)]))

    kept, reasons = [], Counter()
    held_out = [grams(json.loads(l)["messages"][1]["content"])
                for l in open(a.exclude, encoding="utf-8")] if a.exclude else []
    for r in rows:
        if not r["text"]:
            r["problems"] = ["not_generated"]
        else:
            r["problems"] = rule_problems(r)
            if not r.get("recheck"):
                r["problems"].append("not_rechecked")
            else:
                r["problems"] += [f"mismatch:{k}" for k in
                                  ("intent", "payment_status", "delivery_status", "order_id", "human_review")
                                  if r["recheck"].get(k) != r["label"][k]]
            g = grams(r["text"])
            if any(len(g & h) / max(1, len(g | h)) > 0.4 for h in held_out):
                r["problems"].append("similar_to_eval")
            if any(len(g & h) / max(1, len(g | h)) > 0.6 for _, h in kept):
                r["problems"].append("near_duplicate")
        reasons.update(r["problems"])
        if not r["problems"]:
            kept.append((r, grams(r["text"])))

    a.out.mkdir(parents=True, exist_ok=True)

    def dump(name, items):
        (a.out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")

    dump("sft.jsonl", [{"id": r["id"], "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": r["text"]},
        {"role": "assistant", "content": json.dumps(r["label"], ensure_ascii=False, separators=(",", ":"))}]}
        for r, _ in kept])
    dump("scenarios.jsonl", [r for r, _ in kept])  # 어려운 사례 종류 등 분석용 정보
    dump("rejected.jsonl", [r for r in rows if r["problems"]])
    lens = sorted(len(r["text"]) for r, _ in kept) or [0]
    report = {"model": model, "check_model": check_model, "seed": a.seed, "requested": a.n, "kept": len(kept), "problems": dict(reasons),
              "seconds": round(time.time() - t0, 1), "text_len_min_median_max": [lens[0], lens[len(lens) // 2], lens[-1]],
              **{k: dict(Counter(str(r["label"][k]) for r, _ in kept)) for k in
                 ("intent", "payment_status", "delivery_status", "required_action", "human_review")},
              "hard_case": dict(Counter(str(r["hard_case"]) for r, _ in kept))}
    (a.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
