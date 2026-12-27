"""자연어 질문과 SQL 쌍을 만든다 (05-4).

한 모델이 질문과 SQL을 쓰고, 다른 모델이 질문만 보고 SQL을 다시 쓴다.
내용이 다른 DB 세 개에서 두 SQL의 실행 결과가 모두 같은 것만 남긴다.
사용 예: OPENAI_API_KEY=... OPENAI_MODEL=... OPENAI_CHECK_MODEL=... python scripts/generate_sql_data.py --n 1000
"""
import argparse
import json
import os
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shop_db import RULES, SYSTEM, build, run, same

ROOT = Path(__file__).resolve().parents[1]
SHAPES = ["숫자 하나로 답하는 집계", "그룹별 집계", "상위 N개", "조건에 맞는 목록", "두 그룹 비교", "비율", "한 번도 없는 것 찾기", "월별 추이", "평균과 비교해 고르기"]
TERMS = ["매출", "판매량", "단골", "품절 임박", "반품률", None, None, None]
FILTERS = ["지역", "회원 등급", "상품 분류", "최근 N일", "특정 월", "주문 상태", "반품 사유", "가격대", "가입 시기", "재고"]
TONES = ["짧은 메신저 말투", "정중한 요청", "명사로 끝나는 메모", "평범한 질문"]
local = threading.local()


def ask(client, model, prompt):
    t = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}]).choices[0].message.content
    return json.loads(t[t.index("{"):t.rindex("}") + 1])


def make(client, writer, checker, seed):
    rng = random.Random(seed)
    facts = {"질문 유형": rng.choice(SHAPES), "넣을 업무 용어": rng.choice(TERMS), "조건": rng.sample(FILTERS, rng.choice([1, 1, 2])), "말투": rng.choice(TONES)}
    row = {"id": f"sql-{seed:05d}", "facts": facts}
    if not hasattr(local, "dbs"):
        local.dbs = [build(s) for s in (0, 1, 2)]
    try:
        o = ask(client, writer, f"{SYSTEM}\n\n{RULES}\n\n가상 쇼핑몰 직원이 할 법한 질문 하나와 정답 SQL을 만드세요. 조건: {json.dumps(facts, ensure_ascii=False)}\n"
                "- 질문만 읽어도 무엇을 조회할지 하나로 정해져야 합니다. 정렬이나 개수가 필요하면 질문에 적으세요.\n"
                "- 업무 용어의 뜻은 질문에 풀어 쓰지 말고 용어만 쓰세요. 테이블이나 열 이름도 질문에 쓰지 마세요.\n"
                '- SQL은 한 줄로 쓰고 끝에 세미콜론을 붙이지 마세요.\nJSON만 출력하세요: {"question":"...","sql":"..."}')
        row |= {"question": o["question"].strip(), "sql": " ".join(o["sql"].split()).rstrip(";")}
        results = [run(db, row["sql"]) for db in local.dbs]
        if any(e for _, e in results):
            row["problem"] = "실행 오류"
        elif not all(r and any(v not in (None, 0) for v in r[0]) for r, _ in results):
            row["problem"] = "빈 결과"
        elif max(len(r) for r, _ in results) > 100:
            row["problem"] = "결과가 너무 많음"
        else:
            row["recheck"] = ask(client, checker, f"{SYSTEM}\n\n{RULES}\n\n질문: {row['question']}\n" 'JSON만 출력하세요: {"sql":"..."}')["sql"]
            row["problem"] = None if same(local.dbs, row["recheck"], row["sql"]) else "두 모델의 결과가 다름"
    except Exception as e:  # noqa: BLE001  실패한 요청은 이유만 남기고 넘어간다
        row["problem"] = type(e).__name__
    return row


def grams(s):
    s = re.sub(r"\s", "", s)
    return {s[i:i + 3] for i in range(len(s) - 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets/sql")
    a = ap.parse_args()
    from openai import OpenAI

    client, writer = OpenAI(timeout=120, max_retries=3), os.environ["OPENAI_MODEL"]
    checker = os.getenv("OPENAI_CHECK_MODEL", writer)
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda s: make(client, writer, checker, s), range(a.n)))
    kept = []
    for r in rows:
        if not r["problem"]:
            g = grams(r["question"])
            if any(len(g & h) / len(g | h) > 0.6 for _, h in kept):
                r["problem"] = "비슷한 질문"
            else:
                kept.append((r, g))
    good = [r for r, _ in kept]
    a.out.mkdir(parents=True, exist_ok=True)
    sft = [{"id": r["id"], "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["sql"]}]}
           for r in good[a.n_test:]]
    for name, part in (("test", good[:a.n_test]), ("train", good[a.n_test:]), ("sft", sft), ("rejected", [r for r in rows if r["problem"]])):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    print(f"통과 {len(good)}건", dict(Counter(r["problem"] for r in rows if r["problem"])))
