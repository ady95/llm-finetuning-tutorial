"""딱딱한 안내문을 가상 쇼핑몰의 말투로 바꾸는 합성 데이터를 만든다 (04-2).

상황과 숫자는 코드가 정하고 문장만 LLM이 쓴다. 말투 규칙을 하나라도 어기면 버린다.
사용 예: OPENAI_API_KEY=... OPENAI_MODEL=... python scripts/generate_style_data.py --n 320
"""
import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = "안내문을 우리 가게 말투로 바꿔 주세요."
GUIDE = """[말투 규칙]
1. 첫 문장은 "네, 고객님." 입니다.
2. 나머지 문장은 모두 "요."로 끝나는 해요체입니다.
3. 한 문장은 공백을 포함해 35자를 넘지 않습니다.
4. 첫 문장을 포함해 2~5문장입니다.
5. 느낌표, 물음표, 이모지, 괄호를 쓰지 않습니다.
6. 안내문의 숫자를 빠뜨리거나 바꾸지 않고, 없는 내용을 더하지 않습니다."""

TOPICS = ["배송 지연", "환불 처리 기간", "교환 방법", "반품 배송비", "재입고 일정", "쿠폰 사용 조건", "적립금 소멸", "영업 시간 변경",
          "포장 서비스", "설치 예약", "부분 취소", "무료 배송 기준", "사전 예약 판매", "품절에 따른 주문 취소", "보증 기간", "수리 접수"]
PRODUCTS = ["운동화", "커튼", "전기포트", "책상", "이불", "헤드폰", "화분", "자전거", "텀블러", "식탁 의자", "우산", "베개"]
LENGTH = ["한 문장", "두 문장", "세 문장"]
SHAPE = ["공문처럼 딱딱한 문체", "명사로 끝나는 메모체", "길게 이어지는 설명문", "약관처럼 조건을 나열하는 문체"]


def check(source, answer):
    """어긴 규칙의 이름을 돌려준다. 평가할 때도 같은 함수를 쓴다."""
    bad = []
    parts = [s.strip() for s in re.findall(r"[^.]+(?:\.(?=\d)[^.]*)*\.?", answer.strip()) if s.strip()]
    if not answer.strip().startswith("네, 고객님."):
        bad.append("첫 문장")
    if any(not s.endswith("요.") for s in parts[1:]):
        bad.append("해요체")
    if any(len(s) > 35 for s in parts):
        bad.append("문장 길이")
    if not 2 <= len(parts) <= 5:
        bad.append("문장 수")
    if re.search(r"[!?()\[\]]|[\U0001F300-\U0001FAFF\u2600-\u27BF]", answer):
        bad.append("금지 기호")
    nums = lambda t: sorted(re.findall(r"\d+", t.replace(",", "")))
    if set(nums(source)) != set(nums(answer)):
        bad.append("숫자")
    return bad


def to_sft(r):
    return {"id": r["id"], "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["source"]},
                                        {"role": "assistant", "content": r["answer"]}]}


def make(client, model, seed):
    rng = random.Random(seed)
    facts = {"주제": rng.choice(TOPICS), "상품": rng.choice(PRODUCTS), "넣을 숫자": sorted(rng.sample(range(2, 60), rng.choice([1, 2, 2, 3]))),
             "안내문 길이": rng.choice(LENGTH), "안내문 문체": rng.choice(SHAPE)}
    prompt = ("가상 쇼핑몰의 안내문과, 그것을 가게 말투로 바꾼 글을 한 쌍 만드세요. 이름, 전화번호, 주소, 실제 회사 이름은 쓰지 마세요.\n"
              f"안내문은 아래 조건대로 쓰고, 넣을 숫자는 아라비아 숫자로 모두 쓰되 다른 숫자는 쓰지 마세요. 숫자에는 상황에 맞는 단위를 붙이세요.\n{json.dumps(facts, ensure_ascii=False)}\n\n"
              f"바꾼 글은 이 규칙을 지키세요.\n{GUIDE}\n\n" 'JSON만 출력하세요: {"source":"안내문","answer":"바꾼 글"}')
    try:
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
        t = r.choices[0].message.content
        o = json.loads(t[t.index("{"):t.rindex("}") + 1])
        return {"id": f"style-{seed:05d}", "facts": facts, "source": o["source"].strip(), "answer": o["answer"].strip()}
    except Exception as e:  # noqa: BLE001  실패한 요청은 이유만 남기고 넘어간다
        return {"id": f"style-{seed:05d}", "error": type(e).__name__}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets/style")
    a = ap.parse_args()
    from openai import OpenAI

    client, model = OpenAI(timeout=90, max_retries=2), os.environ["OPENAI_MODEL"]
    with ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(lambda s: make(client, model, s), range(a.n)))
    kept, dropped, seen = [], [], set()
    for r in rows:
        r["problems"] = [r["error"]] if "error" in r else check(r["source"], r["answer"])
        if "source" in r and r["source"] in seen:
            r["problems"].append("중복")
        seen.add(r.get("source"))
        (dropped if r["problems"] else kept).append(r)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("test", kept[:a.n_test]), ("train", kept[a.n_test:]), ("rejected", dropped)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    # 학습 스크립트가 읽는 대화 형식. 시스템 프롬프트에는 규칙을 적지 않는다
    (a.out / "sft.jsonl").write_text("".join(json.dumps(to_sft(r), ensure_ascii=False) + "\n" for r in kept[a.n_test:]), encoding="utf-8")
    print(f"통과 {len(kept)}건, 제외 {len(dropped)}건")
