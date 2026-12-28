"""여러 단계를 거쳐야 풀리는 계산과 논리 문제를 코드로 만든다 (08-5). 정답도 코드가 계산하므로 채점에 사람이 필요 없다.

출력: datasets/math/train.jsonl, test.jsonl (문제가 겹치지 않는다)
사용 예: python scripts/generate_math_data.py
"""
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "datasets/math"
ITEMS = ["공책", "연필", "머그컵", "양말", "우산", "수건", "손전등", "화분"]
NAMES = ["가람", "나래", "다온", "라온", "마루", "바다", "사랑", "아름"]


def j(word, pair):
    """받침이 있으면 앞의 조사를, 없으면 뒤의 조사를 붙인다. 숫자는 읽는 소리로 판단한다. 예: j("나래", "은는") -> "나래는" """
    last = str(word)[-1]
    has = last in "013678" if last.isdigit() else (ord(last) - 0xAC00) % 28 > 0
    return f"{word}{pair[0] if has else pair[1]}"


def cart(r):
    a, b = r.sample(ITEMS, 2)
    pa, pb, na, nb = r.randrange(11, 60) * 100, r.randrange(11, 60) * 100, r.randrange(3, 10), r.randrange(3, 10)
    off, ship = r.choice([10, 20, 30]), r.choice([2500, 3000, 3500])
    total = pa * na + pb * nb
    return (f"{j(a, '은는')} 한 개에 {pa}원, {j(b, '은는')} 한 개에 {pb}원입니다. {a} {na}개와 {b} {nb}개를 사면 전체 금액에서 {off}%를 깎아 주고, 그 뒤에 배송비 {ship}원을 더합니다. 내야 할 돈은 모두 몇 원인가요?",
            total * (100 - off) // 100 + ship)


def count(r):
    lo, hi = r.randrange(10, 60), r.randrange(120, 260)
    a, b = r.choice([(3, 5), (4, 6), (6, 9), (3, 7), (4, 10)])
    return f"{lo}부터 {hi}까지의 자연수 가운데 {a}의 배수이면서 {b}의 배수는 아닌 수는 몇 개인가요?", sum(x % a == 0 and x % b != 0 for x in range(lo, hi + 1))


def tank(r):
    start, inn, out = r.randrange(20, 90), r.randrange(12, 30), r.randrange(3, 11)
    t1, t2 = r.randrange(4, 12), r.randrange(4, 12)
    return (f"물통에 물이 {start}리터 있습니다. 1분에 {inn}리터씩 넣으면서 동시에 1분에 {out}리터씩 빠져나갑니다. {t1}분 뒤에 물 넣기를 멈추고 {t2}분 동안 빠져나가게만 두면 물은 몇 리터 남나요?",
            start + (inn - out) * t1 - out * t2)


def line(r):
    n = r.randrange(18, 45)
    a, b = r.sample(NAMES, 2)
    front, gap = r.randrange(3, 8), r.randrange(2, 7)
    back = n - (front + gap + 1)
    return f"{n}명이 한 줄로 서 있습니다. {j(a, '은는')} 앞에서 {front}번째이고, {j(a, '과와')} {b} 사이에는 {gap}명이 있으며 {j(b, '이가')} 더 뒤에 있습니다. {j(b, '은는')} 뒤에서 몇 번째인가요?", back + 1


def reverse(r):
    x, a, b, c = r.randrange(6, 40), r.randrange(3, 9), r.randrange(5, 40), r.randrange(2, 6)
    return f"어떤 수에 {j(a, '을를')} 곱하고 {j(b, '을를')} 더한 다음 {j(c, '을를')} 곱했더니 {j((x * a + b) * c, '이가')} 되었습니다. 어떤 수에 {j(c, '을를')} 곱하고 {j(b, '을를')} 더하면 얼마인가요?", x * c + b


def main():
    r, seen, rows = random.Random(0), set(), []
    kinds = [cart, count, tank, line, reverse]
    while len(rows) < 1200:
        f = kinds[len(rows) % len(kinds)]
        q, y = f(r)
        if q in seen or y <= 0:
            continue
        seen.add(q)
        rows.append({"kind": f.__name__, "question": q, "answer": y})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("test", rows[:200]), ("train", rows[200:])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
        print(name, len(data))


if __name__ == "__main__":
    main()
