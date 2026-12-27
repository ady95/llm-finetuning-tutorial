"""지식 학습 실험용 가상 규정을 만든다 (06장).

품목 40개 x 규정 5가지 = 사실 200개. 값은 코드가 무작위로 정하고, 규정 문서와 질문 표현만 LLM이 쓴다.
문서에 값이 하나라도 빠지거나 다른 숫자가 섞이면 버린다.
사용 예: OPENAI_API_KEY=... OPENAI_MODEL=... python scripts/generate_policy_data.py
"""
import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ["운동화", "커튼", "전기포트", "책상", "이불", "헤드폰", "화분", "자전거", "텀블러", "우산", "베개", "선풍기", "카메라", "기타", "텐트", "가습기",
         "손목시계", "프라이팬", "모니터", "키보드", "등산화", "여행 가방", "스탠드 조명", "유모차", "블렌더", "소파", "거울", "안경테", "캠핑 의자", "토스터",
         "러닝머신", "청소기", "책장", "수영복", "전동 칫솔", "도자기 그릇", "블루투스 스피커", "겨울 외투", "사무용 의자", "공기청정기"]
# 규정 이름, 단위, 고를 수 있는 값. 같은 규정 안에서는 품목마다 값이 모두 다르다
FIELDS = {"return_days": ("반품 기한", "일", range(3, 60)), "return_fee": ("반품 배송비", "원", range(2100, 9900, 100)),
          "warranty": ("무상 보증 기간", "개월", range(2, 70)), "inspect": ("반품 검수 시간", "시간", range(5, 96)),
          "desk": ("전담 창구 번호", "번", range(101, 990))}
STYLES = ["사내 규정집 조항", "신입 직원 교육 자료", "고객 안내문", "상담원끼리 주고받는 인수인계 메모", "질문과 대답이 없는 짧은 설명문",
          "업무 공지", "창고 직원을 위한 작업 안내", "월간 소식지의 짧은 기사", "품목 소개를 겸한 안내", "점검 회의 기록"]


def numbers(text):
    return set(re.findall(r"\d+", text.replace(",", "")))


def make_facts(seed):
    rng = random.Random(seed)
    cols = {f: rng.sample(list(v[2]), len(ITEMS)) for f, v in FIELDS.items()}
    return [{"item": it, **{f: cols[f][i] for f in FIELDS}} for i, it in enumerate(ITEMS)]


def ask(client, model, prompt):
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], response_format={"type": "json_object"})
    return json.loads(r.choices[0].message.content)


def make_doc(client, model, fact, k):
    lines = "\n".join(f"- {FIELDS[f][0]}: {fact[f]}{FIELDS[f][1]}" for f in FIELDS)
    order = random.Random(f"{fact['item']}-{k}").sample(list(FIELDS), len(FIELDS))
    prompt = (f"가상 쇼핑몰인 우리 가게의 '{fact['item']}' 규정을 아래 문체로 쓰세요. JSON으로 {{\"text\": \"...\"}}만 출력하세요.\n[규정]\n{lines}\n"
              f"[문체] {STYLES[k % len(STYLES)]}\n[조건]\n- 3~6문장. 규정은 {', '.join(FIELDS[f][0] for f in order)} 순서로 다룹니다\n"
              "- 다섯 가지 값을 모두 아라비아 숫자로 한 번 이상 쓰고, 다른 숫자는 절대 쓰지 않습니다 (날짜, 순번, 개수도 금지)\n"
              f"- '{fact['item']}'이라는 이름을 두 번 이상 씁니다\n- 회사 이름, 사람 이름, 전화번호, 주소는 쓰지 않습니다. 규정에 없는 조건을 지어내지 않습니다")
    want = {str(fact[f]) for f in FIELDS}
    for _ in range(4):
        text = ask(client, model, prompt).get("text", "")
        if isinstance(text, str) and numbers(text) == want and text.count(fact["item"]) >= 2:
            return {"item": fact["item"], "variant": k, "style": STYLES[k % len(STYLES)], "text": text.strip()}
    return None


def make_questions(client, model, field, n):
    name, unit, _ = FIELDS[field]
    out = []
    for _ in range(6):
        prompt = (f"쇼핑몰 고객이나 직원이 어떤 품목의 '{name}'(단위: {unit})을 묻는 질문을 {n}개 만드세요. JSON으로 {{\"questions\": [...]}}만 출력하세요.\n"
                  "- 품목 이름이 들어갈 자리는 정확히 {item}으로 적고, 질문마다 한 번만 씁니다. {item} 바로 뒤에는 조사를 붙이지 않습니다\n"
                  "- 말투, 어순, 단어를 서로 다르게 합니다. 답은 언제나 숫자 하나여야 합니다\n- 질문에 숫자를 쓰지 않습니다\n"
                  f"- 다른 규정({', '.join(v[0] for k, v in FIELDS.items() if k != field)})을 묻는 질문으로 오해될 표현은 피합니다")
        for q in ask(client, model, prompt).get("questions", []):
            if isinstance(q, str) and q.count("{item}") == 1 and not re.search(r"\d", q) and re.search(r"\{item\}(\s|$)", q) and q not in out:
                out.append(q)
        if len(out) >= n:
            return out[:n]
    raise RuntimeError(f"{field}: 질문이 {len(out)}개뿐입니다")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=10, help="품목마다 만들 문서 수")
    ap.add_argument("--questions", type=int, default=30, help="규정마다 만들 질문 표현 수. 뒤의 6개는 시험용")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets/policy")
    a = ap.parse_args()
    from openai import OpenAI
    client, model = OpenAI(), os.environ["OPENAI_MODEL"]
    facts = make_facts(42)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1), encoding="utf-8")
    with ThreadPoolExecutor(a.workers) as ex:
        qs = {f: ex.submit(make_questions, client, model, f, a.questions) for f in FIELDS}
        docs = [ex.submit(make_doc, client, model, fact, k) for k in range(a.variants) for fact in facts]
        qs = {f: {"train": q.result()[:-6], "test": q.result()[-6:]} for f, q in qs.items()}
        docs = [d.result() for d in docs]
    (a.out / "questions.json").write_text(json.dumps(qs, ensure_ascii=False, indent=1), encoding="utf-8")
    good = [d for d in docs if d]
    (a.out / "docs.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in good), encoding="utf-8")
    print(f"문서 {len(good)}/{len(docs)}건, 질문 표현 {sum(len(v['train']) + len(v['test']) for v in qs.values())}개")


if __name__ == "__main__":
    main()
