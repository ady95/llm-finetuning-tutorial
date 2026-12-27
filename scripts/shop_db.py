"""05-4의 가상 쇼핑몰 데이터베이스. 내용은 모두 난수로 만들며, 시드가 같으면 항상 같은 DB가 나온다."""
import random
import sqlite3
import time
from datetime import date, timedelta

TODAY = date(2026, 6, 30)
SCHEMA = """CREATE TABLE members (id INTEGER PRIMARY KEY, grade TEXT, region TEXT, joined_on TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price INTEGER, stock INTEGER);
CREATE TABLE orders (id INTEGER PRIMARY KEY, member_id INTEGER, ordered_on TEXT, status TEXT);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, qty INTEGER, unit_price INTEGER);
CREATE TABLE returns (id INTEGER PRIMARY KEY, order_id INTEGER, reason TEXT, requested_on TEXT);"""
VALUES = """grade: BASIC, SILVER, GOLD / region: 서울, 경기, 부산, 대구, 광주, 제주
category: 의류, 신발, 가구, 가전, 생활 / status: PAID, SHIPPED, DELIVERED, CANCELED
reason: 단순 변심, 불량, 오배송, 사이즈 / 날짜는 'YYYY-MM-DD' 문자열 / 오늘은 2026-06-30"""
RULES = """[업무 용어]
- 매출: 취소(CANCELED)되지 않은 주문의 qty * unit_price 합계
- 판매량: 취소되지 않은 주문의 qty 합계
- 단골: 취소되지 않은 주문이 5건 이상인 회원
- 품절 임박: 재고가 1개 이상 10개 이하인 상품 (0개는 품절)
- 반품률: 반품이 접수된 주문 수 / 배송 완료(DELIVERED) 주문 수
- 최근 N일: 오늘을 포함한 N일
[출력 규칙]
- 비율은 퍼센트로 바꿔 소수 첫째 자리까지 반올림
- 여러 그룹을 비교할 때는 그룹마다 한 행
- 질문이 요구한 값만 조회하고, 상품은 name, 회원은 id로 표시"""
SYSTEM = f"질문에 답하는 SQLite 쿼리 하나만 출력하세요.\n\n{SCHEMA}\n\n{VALUES}"

NAMES = {"의류": ["반팔 티셔츠", "후드 집업", "린넨 셔츠", "청바지", "니트 조끼", "바람막이"], "신발": ["러닝화", "샌들", "로퍼", "장화", "등산화", "슬리퍼"],
         "가구": ["원목 책상", "식탁 의자", "수납장", "침대 협탁", "책장", "접이식 테이블"], "가전": ["전기포트", "선풍기", "무선 청소기", "헤드폰", "가습기", "토스터"],
         "생활": ["텀블러", "우산", "베개", "수건 세트", "빨래 바구니", "커튼"]}


def build(seed=0):
    rng, db = random.Random(seed), sqlite3.connect(":memory:", check_same_thread=False)
    day = lambda lo, hi: (TODAY - timedelta(days=rng.randint(lo, hi))).isoformat()
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO members VALUES (?,?,?,?)", [
        (i, rng.choices(["BASIC", "SILVER", "GOLD"], [6, 3, 1])[0], rng.choice(["서울", "경기", "부산", "대구", "광주", "제주"]), day(0, 900)) for i in range(1, 201)])
    items = [(n, c) for c, ns in NAMES.items() for n in ns]
    products = [(i, n, c, rng.randint(5, 200) * 1000, rng.choice([0, rng.randint(1, 10), rng.randint(11, 200), rng.randint(11, 200)])) for i, (n, c) in enumerate(items, 1)]
    db.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)
    rid = 0
    for oid in range(1, 701):
        # 주문하지 않은 회원과 팔리지 않은 상품이 생기게 일부는 뺀다
        ago = rng.randint(0, 400)
        status = rng.choices(["PAID", "SHIPPED", "DELIVERED", "CANCELED"], [1, 1, 7, 1.5] if ago > 7 else [4, 4, 1, 1])[0]
        on = TODAY - timedelta(days=ago)
        db.execute("INSERT INTO orders VALUES (?,?,?,?)", (oid, min(rng.randint(1, 180), rng.randint(1, 180)), on.isoformat(), status))
        for p in rng.sample(products[:-2], rng.choice([1, 1, 2, 3])):
            db.execute("INSERT INTO order_items VALUES (?,?,?,?)", (oid, p[0], rng.randint(1, 4), p[3] - rng.choice([0, 0, 1000])))
        if status == "DELIVERED" and rng.random() < 0.15:
            rid += 1
            db.execute("INSERT INTO returns VALUES (?,?,?,?)", (rid, oid, rng.choice(["단순 변심", "불량", "오배송", "사이즈"]), min(TODAY, on + timedelta(days=rng.randint(1, 10))).isoformat()))
    db.commit()
    db.execute("PRAGMA query_only = ON")   # 모델이 쓴 쿼리가 데이터를 고치지 못하게 막는다
    return db


def run(db, sql, seconds=3):
    """(행 목록, 오류). 조회가 아닌 문장과 오래 걸리는 쿼리는 오류로 돌려준다."""
    sql = sql.strip().removeprefix("```sql").removeprefix("```").removesuffix("```").strip()
    if not sql.lower().startswith(("select", "with")):
        return None, "조회문이 아님"
    end = time.time() + seconds
    db.set_progress_handler(lambda: time.time() > end, 10000)
    try:
        return db.execute(sql).fetchall(), None
    except (sqlite3.Error, sqlite3.Warning) as e:
        return None, str(e)
    finally:
        db.set_progress_handler(None, 0)


def same(dbs, sql, gold):
    """모든 DB에서 실행 결과가 같으면 True. 열 순서는 보지 않고, 정답에 ORDER BY가 있을 때만 행 순서를 본다."""
    for db in dbs:
        (a, err), (b, _) = run(db, sql), run(db, gold)
        if err or b is None:
            return False
        norm = lambda rows: [tuple(sorted(str(round(v, 4) if isinstance(v, float) else v).removesuffix(".0") for v in r)) for r in rows]
        a, b = norm(a), norm(b)
        if a != b if "order by" in gold.lower() else sorted(a) != sorted(b):
            return False
    return True
