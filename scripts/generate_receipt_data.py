"""가상 영수증 이미지와 정답 JSON을 만든다 (부록 E). 가게, 품목, 금액은 모두 지어낸 것이고 이미지는 코드로 그린다.

평가용 영수증은 학습 때 없던 글꼴, 배치, 가게 이름을 쓴다.
사용 예: uv run python scripts/generate_receipt_data.py --out datasets/receipt
"""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = {"train": ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf", "/usr/share/fonts/truetype/unfonts-core/UnBatang.ttf"],
         "test": ["/usr/share/fonts/truetype/baekmuk/gulim.ttf", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"]}
STORES = {"train": ["가람식당", "나루카페", "다온문구", "라온마트", "마루분식", "바다횟집", "새솔서점", "아침빵집", "자람약국", "한들철물"],
          "test": ["고운국수", "노을찻집", "두레상회", "미르김밥", "봄내꽃집", "솔빛슈퍼"]}
GOODS = ["김치찌개", "비빔국수", "아메리카노", "카페라떼", "볼펜", "공책", "생수", "우유", "식빵", "크림빵", "건전지", "종이컵", "물티슈", "돈가스", "만두", "녹차", "휴지", "사과", "테이프", "가위"]
PAY = {"CARD": ["신용카드", "카드결제", "체크카드"], "CASH": ["현금", "현금결제"], "TRANSFER": ["계좌이체"]}
SYSTEM = "영수증 이미지를 읽고 지정된 JSON으로만 답하세요."
SPEC = """

[형식]
{"store":"가게 이름","date":"YYYY-MM-DD","total":실제로 낸 금액,"discount":할인 금액 또는 null,"payment":"CARD | CASH | TRANSFER","kinds":품목의 종류 수}
[규칙]
- total은 할인을 뺀 뒤 실제로 낸 금액(원)입니다. 할인 전 금액, 받은 현금, 거스름돈이 아닙니다.
- discount는 영수증에 할인이 있을 때만 양수로 쓰고, 없으면 null입니다.
- 신용카드와 체크카드는 CARD, 현금은 CASH, 계좌이체는 TRANSFER입니다.
- kinds는 수량이 아니라 줄로 나뉜 품목이 몇 가지인지 센 값입니다."""


def make(rng, split):
    items = [(g, rng.randrange(5, 120) * 100, rng.randrange(1, 5)) for g in rng.sample(GOODS, rng.randrange(1, 7))]
    before = sum(p * n for _, p, n in items)
    off = rng.choice([None, None, max(100, before // rng.choice([10, 20]) // 100 * 100)])
    pay = rng.choices(list(PAY), [5, 3, 2])[0]
    y, m, d = 2026, rng.randrange(1, 13), rng.randrange(1, 29)
    shown = rng.choice([f"{y}-{m:02d}-{d:02d}", f"{y}.{m:02d}.{d:02d}", f"{y % 100}/{m:02d}/{d:02d}", f"{y}년 {m}월 {d}일"])
    gold = {"store": rng.choice(STORES[split]), "date": f"{y}-{m:02d}-{d:02d}", "total": before - (off or 0), "discount": off, "payment": pay, "kinds": len(items)}
    return items, before, shown, gold


def draw(rng, split, items, before, shown, gold):
    font = rng.choice(FONTS[split])
    size = rng.randrange(20, 27)
    small, big = ImageFont.truetype(font, size), ImageFont.truetype(font, size + 12)
    w, line = 520, size + 12
    img = Image.new("L", (w, 1100), rng.randrange(235, 256))
    d, y, ink = ImageDraw.Draw(img), 30, rng.randrange(0, 70)

    def row(left, right="", f=small):
        nonlocal y
        d.text((30, y), left, font=f, fill=ink)
        d.text((w - 30 - d.textlength(right, font=f), y), right, font=f, fill=ink)
        y += line + (12 if f is big else 0)

    def rule():
        nonlocal y
        d.line((30, y + 6, w - 30, y + 6), fill=ink, width=1)
        y += 18
    word = rng.choice(PAY[gold["payment"]])
    paid = gold["total"] if gold["payment"] != "CASH" else -(-gold["total"] // 10000) * 10000
    top = split == "train"  # 학습용은 가게와 날짜가 위에, 평가용은 가게가 아래에 있기도 하다
    low = not top and rng.random() < 0.5
    row("영 수 증" if low else gold["store"], f=big)
    row(rng.choice(["거래일시", "판매일", "일자"]), f"{shown} {rng.randrange(9, 21):02d}:{rng.randrange(60):02d}")
    rule()
    for g, p, n in items:
        if top:
            row(f"{g} x{n}", f"{p * n:,}")
        else:
            row(g)
            row(f"  {p:,} x {n}", f"{p * n:,}")
    rule()
    if gold["discount"]:
        row(rng.choice(["합계", "주문금액"]), f"{before:,}")
        row(rng.choice(["할인", "쿠폰 할인", "회원 할인"]), f"-{gold['discount']:,}")
    row(rng.choice(["결제금액", "받을 금액", "청구금액"]), f"{gold['total']:,}")
    row(word, f"{paid:,}")
    if paid > gold["total"]:
        row("거스름돈", f"{paid - gold['total']:,}")
    if low:
        rule()
        row("판매자", gold["store"])
    row("이용해 주셔서 감사합니다")
    img = img.crop((0, 0, w, y + 30))
    # 사진처럼 조금 기울이고, 흐리게 하고, 얼룩을 더한다
    img = img.rotate(rng.uniform(-4, 4), expand=True, fillcolor=rng.randrange(90, 200), resample=Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.3)))
    noise = Image.frombytes("L", img.size, rng.randbytes(img.size[0] * img.size[1]))
    return Image.blend(img, noise, rng.uniform(0.05, 0.22))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--out", type=Path, default=Path("datasets/receipt"))
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    for split, n in (("train", a.train), ("test", a.test)):
        rows = []
        for i in range(n):
            rng = random.Random(f"receipt-{split}-{i}")
            made = make(rng, split)
            name = f"images/{split}-{i:04d}.png"
            draw(rng, split, *made).save(a.out / name)
            rows.append({"id": f"{split}-{i:04d}", "image": name, "label": made[3]})
        (a.out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("학습", a.train, "평가", a.test, "저장", a.out)


if __name__ == "__main__":
    main()
