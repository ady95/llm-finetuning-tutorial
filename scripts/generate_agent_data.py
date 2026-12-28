"""여러 단계를 거치는 도구 호출 데이터를 만든다 (09-4). 주문 상황과 올바른 순서는 코드가 정하고 문의 문장만 LLM이 쓴다.

사용 예: python scripts/generate_agent_data.py --train 300 --test 130 --out datasets/agent
"""
import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_env import LIMIT, RULES, SYSTEM, TOOLS, call_text, plan, run

TEST_ITEMS = ["무선 청소기", "등산 배낭", "스탠드 조명", "전자레인지", "기계식 키보드", "방수 재킷"]
ITEMS = {"train": ["전기포트", "러닝화", "블루투스 스피커", "가습기", "여행 가방", "책상 의자", "커피 머신", "겨울 이불"],
         "test": TEST_ITEMS, "final": TEST_ITEMS}
KINDS = {"ask": "주문번호 없이 {what}를 요청함. 주문번호를 모른다는 말은 해도 되고 안 해도 됨", "info": "배송이 어디까지 됐는지 또는 얼마에 샀는지만 물음",
         "cancel": "주문을 취소해 달라고 함", "refund": "마음이 바뀌어(고장이 아님) 환불해 달라고 함", "broken": "받은 물건이 고장 나거나 깨져 있어서 해결해 달라고 함"}
TONES = ["짧은 메신저 말투", "정중한 말투", "급한 말투", "사정을 길게 설명하는 말투"]
DONE = {"CANCELLED": "주문을 취소했습니다.", "REFUNDED": "전액 환불해 드렸습니다.", "RESHIPPED": "새 상품을 보내 드리겠습니다.",
        "PENDING": "담당자의 승인을 요청했습니다. 결과가 나오면 알려 드리겠습니다.", "DENIED": "규정상 처리해 드리기 어렵습니다."}
STATUS = {"PREPARING": "상품을 준비하고 있습니다.", "SHIPPING": "배송 중입니다.", "DELIVERED": "배송이 끝났습니다."}


def scenario(rng, split, i):
    kind = rng.choices(["ask", "info", "cancel", "refund", "broken"], [12, 10, 16, 28, 34])[0]
    status = rng.choices(["PREPARING", "SHIPPING", "DELIVERED"], [5, 4, 1] if kind == "cancel" else [1, 1, 8])[0]
    amount = rng.choice([rng.randrange(150, LIMIT // 100) * 100, rng.randrange(LIMIT // 100 + 1, 4000) * 100])
    days = rng.choice([rng.randrange(1, 15), rng.randrange(1, 15), rng.randrange(15, 31), rng.randrange(31, 60)]) if status == "DELIVERED" else None
    world = {"order_id": f"ORD-{rng.randrange(10**7):07d}", "item": rng.choice(ITEMS[split]), "amount": amount, "status": status, "days": days, "stock": rng.choice([0, 0, 3, 12])}
    what = KINDS[kind].format(what=rng.choice(["환불", "주문 취소", "고장 난 물건의 교환"]))
    return {"id": f"agent-{split}-{i:04d}", "kind": kind, "world": world,
            "brief": {"용건": what, "상품": world["item"], "주문번호": "쓰지 않음" if kind == "ask" else world["order_id"], "말투": rng.choice(TONES)}}


WRITE = """가상 쇼핑몰 고객이 상담창에 남긴 한국어 문의를 상황표마다 하나씩 쓰세요.
- 용건이 분명히 드러나야 하고 주문번호는 적힌 그대로 씁니다. 금액, 날짜, 며칠 지났는지는 쓰지 마세요.
- 고장이나 파손 문의에서는 증상을 말하되 환불과 교환 중 하나를 고르지 말고 해결해 달라고만 하세요. 환불 문의에서는 고장이 아니라 마음이 바뀐 사정을 말하세요.
- 문장을 서로 다르게 쓰고 이름과 연락처는 쓰지 마세요.
- JSON만 출력하세요: {"items":[{"번호":0,"text":"..."}]}

상황표:
"""
CHECK = """문의마다 용건을 하나로 고르세요. ask(어떤 요청이든 온전한 ORD-숫자 7자리 주문번호가 없음) / info(배송이나 금액만 물음) / cancel(취소) / refund(마음이 바뀐 환불) / broken(고장이나 파손)
JSON만 출력하세요: {"items":[{"번호":0,"kind":"..."}]}

문의:
"""


def steps(row, rules=False, hint=False):
    """문의 하나를 도구 호출 단계마다 학습 예시 하나로 나눈다."""
    w, msgs, out = row["world"], [{"role": "system", "content": SYSTEM + (RULES if rules else "")}, {"role": "user", "content": row["text"]}], []
    calls = plan(row["kind"], w)
    if row["kind"] == "ask":
        last = "확인해 드리려면 주문번호가 필요합니다. ORD-로 시작하는 주문번호를 알려 주시겠어요?"
    elif row["kind"] == "info":
        last = f"{w['item']} 주문 금액은 {w['amount']:,}원이고, 지금 {STATUS[w['status']]}"
    else:
        last = DONE[calls[-1][1]["result"]]
    for name, args in calls:
        text = call_text(name, args)
        out.append([*msgs, {"role": "assistant", "content": text}])
        msgs = [*msgs, {"role": "assistant", "content": text}, {"role": "tool", "content": json.dumps(run(w, name, args, hint=hint), ensure_ascii=False)}]
    return [*out, [*msgs, {"role": "assistant", "content": last}]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--test", type=int, default=130)
    ap.add_argument("--final", type=int, default=0, help="방법을 고른 뒤 한 번만 쓸 새 평가 문제 수")
    ap.add_argument("--variants", action="store_true", help="이미 만든 train.jsonl로 규정을 적은 학습 파일과 코드의 판단을 적은 학습 파일을 만든다. API를 쓰지 않는다")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.variants:
        rows = [json.loads(l) for l in open(a.out / "train.jsonl", encoding="utf-8")]
        for name, opt in (("sft_rules", {"rules": True}), ("sft_hint", {"hint": True})):
            data = [{"id": f"{r['id']}-{k}", "tools": TOOLS, "messages": m} for r in rows for k, m in enumerate(steps(r, **opt))]
            (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
            print(name, len(data))
        return
    from openai import OpenAI

    from generate_support_data import PII, ask
    client, model = OpenAI(timeout=120, max_retries=0), os.environ["OPENAI_MODEL"]
    checker = os.getenv("OPENAI_CHECK_MODEL", model)
    rows = [scenario(random.Random(f"{split}-{i}"), split, i) for split, n in (("train", a.train), ("test", a.test), ("final", a.final)) for i in range(n)]

    def work(chunk):
        got = ask(client, model, WRITE + json.dumps([{"번호": i, **r["brief"]} for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk))
        for i, r in enumerate(chunk):
            r["text"] = str(got.get(i, {}).get("text", "")).strip()
        seen = ask(client, checker, CHECK + json.dumps([{"번호": i, "text": r["text"]} for i, r in enumerate(chunk)], ensure_ascii=False), len(chunk)) if got else {}
        for i, r in enumerate(chunk):
            r["ok"] = seen.get(i, {}).get("kind") == r["kind"] and ((r["world"]["order_id"] in r["text"]) == (r["kind"] != "ask")) and not PII.search(r["text"])

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, [rows[i:i + 5] for i in range(0, len(rows), 5)]))
    a.out.mkdir(parents=True, exist_ok=True)
    parts = {s: [r for r in rows if r["id"].startswith(f"agent-{s}") and r["ok"]] for s in ("train", "test", "final")}
    sft = [{"id": f"{r['id']}-{k}", "tools": TOOLS, "messages": m} for r in parts["train"] for k, m in enumerate(steps(r))]
    for name, data in (*parts.items(), ("sft", sft)):
        if not data:
            continue
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "ok"}, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    print(json.dumps({"model": model, "check_model": checker, "asked": len(rows), "train": len(parts["train"]), "test": len(parts["test"]), "sft_steps": len(sft),
                      "test_kinds": dict(Counter(r["kind"] for r in parts["test"])), "test_results": dict(Counter((plan(r["kind"], r["world"]) or [("", {})])[-1][1].get("result", "-") for r in parts["test"]))}, ensure_ascii=False))
    for r in [r for r in rows if not r["ok"]][:5]:
        print("버림:", r["kind"], r["text"])


if __name__ == "__main__":
    main()
