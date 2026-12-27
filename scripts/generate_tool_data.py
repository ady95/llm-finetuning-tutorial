"""도구 호출 데이터를 만든다 (05-5).

부를 도구와 인자는 코드가 정하고 문의 문장만 LLM이 쓴다. 다른 모델이 문의만 보고 고른 도구와 인자가 정답과 같을 때만 남긴다.
사용 예: OPENAI_API_KEY=... OPENAI_MODEL=... OPENAI_CHECK_MODEL=... python scripts/generate_tool_data.py --n 1000
"""
import argparse
import json
import os
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tool_defs import AGENT, CANCEL, CATEGORY, PLACE, RETURN, TOOLS, grade, render, system

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = ["러닝화", "린넨 셔츠", "원목 책상", "전기포트", "무선 청소기", "텀블러", "수납장", "등산화", "가습기", "커튼", "후드 집업", "식탁 의자"]
BOOKS = ["한국사", "파이썬", "제주 여행", "우주", "요리", "심리학", "정원 가꾸기", "세계 지도"]
TONES = ["짧은 메신저 말투", "정중한 말투", "급한 말투", "두서없이 길게 설명하는 말투", "담담한 말투"]
NONE = {"shop": ["취소나 반품 방법만 묻기", "환불이나 배송에 보통 며칠 걸리는지 묻기", "인사나 감사", "이미 취소했거나 반품을 끝냈다고 알리기만 하기", "매장 위치나 영업 시간 묻기", "상품 관리 방법 묻기"],
        "library": ["반납 연장이 몇 번까지 되는지 묻기", "인사나 감사", "운영 시간 묻기", "이미 책을 반납했다고 알리기만 하기"]}
LABELS = {"order_id": "주문번호", "loan_id": "대출번호", "hour": "시작 시각", "people": "인원", "keyword": "책 제목이나 주제", "product": "상품 이름", "category": "상품 종류"}


def sample_args(name, rng):
    oid = {"order_id": f"ORD-{rng.randint(0, 9999999):07d}"}
    opt = lambda key, make, p: {key: make()} if rng.random() < p else {}
    return {
        "get_order": lambda: oid, "track_delivery": lambda: oid,
        "cancel_order": lambda: oid | {"reason": rng.choice(list(CANCEL))}, "request_return": lambda: oid | {"reason": rng.choice(list(RETURN))},
        "search_products": lambda: {"category": rng.choice(list(CATEGORY))} | opt("max_price", lambda: rng.randint(1, 30) * 10000, .5) | opt("in_stock_only", lambda: True, .3),
        "notify_restock": lambda: {"product": rng.choice(PRODUCTS)}, "transfer_to_agent": lambda: {"reason": rng.choice(list(AGENT))},
        "renew_loan": lambda: {"loan_id": f"LN-{rng.randint(0, 99999):05d}"}, "reserve_room": lambda: {"hour": rng.randint(9, 20), "people": rng.randint(2, 8)},
        "search_books": lambda: {"keyword": rng.choice(BOOKS)} | opt("available_only", lambda: True, .4)}[name]()


def scenario(domain, seed):
    """(정답, 글쓴이 모델에게 줄 지시)."""
    rng = random.Random(f"{domain}-{seed}")
    kind = rng.choices(["call", "ask", "none"], [55, 25, 20])[0]
    if kind == "none":
        topic = rng.choice(NONE[domain])
        return {"kind": "none", "topic": topic}, {"용건": topic, "주의": "실제로 처리해 달라는 요청은 넣지 않는다", "말투": rng.choice(TONES)}
    # 연결 요청에는 되물을 값이 없다
    tools = [t["function"] for t in TOOLS[domain] if kind == "call" or t["function"]["name"] != "transfer_to_agent"]
    t = rng.choice(tools)
    args, props = sample_args(t["name"], rng), t["parameters"]["properties"]
    label, brief = {"kind": kind, "tool": t["name"], "args": args}, {"용건": t["description"], "말투": rng.choice(TONES)}
    say = {k: next((m for c, m in re.findall(r"(\w+)\(([^)]+)\)", props[k]["description"]) if c == v), v) for k, v in args.items()}
    if kind == "ask":
        miss = rng.choice(t["parameters"]["required"])
        label = {"kind": "ask", "tool": t["name"], "missing": miss}
        gone = say.pop(miss)
        what = "이유" if miss == "reason" else LABELS[miss]
        if miss in ("order_id", "loan_id") and rng.random() < .4:
            brief["잘못 적은 번호"] = gone[:-rng.randint(1, 3)]
        else:
            brief["빠뜨릴 것"] = f"{what}. 문의에 전혀 드러나지 않아야 한다"
    brief["넣을 내용"] = {{"max_price": "최고 가격(원)", "in_stock_only": "재고 있는 것만", "available_only": "지금 빌릴 수 있는 것만", "reason": "이유"}.get(k) or LABELS[k]: v for k, v in say.items()}
    if t["name"] == "transfer_to_agent" and rng.random() < .5:
        # 규칙 4를 시험하는 어려운 경우
        brief["함께 말할 다른 요청"] = f"{rng.choice(['반품 접수', '주문 취소', '배송 위치 확인'])}. 주문번호 ORD-{rng.randint(0, 9999999):07d}"
    return label, brief


def ask(client, model, prompt):
    t = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}]).choices[0].message.content
    return json.loads(t[t.index("{"):t.rindex("}") + 1])


def make(client, writer, checker, domain, seed):
    label, brief = scenario(domain, seed)
    row = {"id": f"{domain}-{seed:05d}", "domain": domain, "label": label, "brief": brief, "problem": None}
    try:
        o = ask(client, writer, f"{PLACE[domain]} 고객이 상담창에 쓴 문의 한 건과 상담 도우미의 답을 만드세요. 조건:\n{json.dumps(brief, ensure_ascii=False)}\n"
                "- 번호와 상품 이름은 적힌 그대로 쓰고, 조건에 없는 요청이나 번호, 이름, 연락처는 넣지 마세요. 이유는 분류 이름 대신 상황으로 풀어 쓰세요.\n"
                "- 답은 해요체 한두 문장입니다. 빠졌거나 잘못 적은 값이 있으면 그 값을 물어보고, 정책이나 기간을 물으면 지어내지 말고 확인할 수 없다고 답하세요.\n"
                'JSON만 출력하세요: {"text":"문의","answer":"도우미의 답"}')
        row |= {"text": o["text"].strip(), "answer": render(label["tool"], label["args"]) if label["kind"] == "call" else o["answer"].strip()}
        got = row["recheck"] = ask(client, checker, f"{system(domain, rules=True)}\n\n도구:\n{json.dumps([t['function'] for t in TOOLS[domain]], ensure_ascii=False)}\n\n문의: {row['text']}\n\n"
                                   "도구를 부를지, 되물을지, 그냥 답할지 정하세요. 부르면 kind는 call, 되물으면 ask(missing에 빠진 필수 인자 이름 하나), 그냥 답하면 none입니다. 말하지 않은 선택 인자는 args에 넣지 마세요.\n"
                                   'JSON만 출력하세요: {"kind":"call","tool":"...","args":{},"missing":null}')
        keys = {"call": ["kind", "tool", "args"], "ask": ["kind", "missing"], "none": ["kind"]}[label["kind"]]
        if any(got.get(k) != label[k] for k in keys):
            row["problem"] = "두 모델의 판단이 다름"
        elif re.search(r"(?<!\d)01\d[- ]?\d{3,4}[- ]?\d{4}(?!\d)|@", row["text"]):
            row["problem"] = "연락처 모양"
        elif not grade(label, row["answer"], domain)[0]:
            row["problem"] = "정답이 채점을 통과하지 못함"
    except Exception as e:  # noqa: BLE001  실패한 요청은 이유만 남기고 넘어간다
        row["problem"] = type(e).__name__
    return row


def grams(s):
    s = re.sub(r"ORD-\d+|\s", "", s)
    return {s[i:i + 3] for i in range(len(s) - 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-library", type=int, default=80)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets/tools")
    a = ap.parse_args()
    from openai import OpenAI

    client, writer = OpenAI(timeout=120, max_retries=3), os.environ["OPENAI_MODEL"]
    checker = os.getenv("OPENAI_CHECK_MODEL", writer)
    jobs = [("shop", s) for s in range(a.n)] + [("library", s) for s in range(a.n_library)]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda j: make(client, writer, checker, *j), jobs))
    kept = []
    for r in rows:
        if not r["problem"]:
            g = grams(r["text"])
            if any(len(g & h) / max(1, len(g | h)) > 0.6 for _, h in kept):
                r["problem"] = "비슷한 문의"
            else:
                kept.append((r, g))
    shop, library = [r for r, _ in kept if r["domain"] == "shop"], [r for r, _ in kept if r["domain"] == "library"]
    sft = [{"id": r["id"], "tools": TOOLS["shop"], "messages": [{"role": "system", "content": system("shop")}, {"role": "user", "content": r["text"]}, {"role": "assistant", "content": r["answer"]}]}
           for r in shop[a.n_test:]]
    a.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("test", shop[:a.n_test]), ("library", library), ("train", shop[a.n_test:]), ("sft", sft), ("rejected", [r for r in rows if r["problem"]])):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    print(f"통과 쇼핑몰 {len(shop)}건, 도서관 {len(library)}건", dict(Counter(r["problem"] for r in rows if r["problem"])), dict(Counter(r["label"]["kind"] for r in shop)))
