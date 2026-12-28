"""고객 문의를 학습 데이터로 쓰기 전에 연락처 같은 값을 자리표로 바꾼다 (10-5). GPU 없이 실행한다.

주문번호처럼 업무에 필요한 값은 그대로 둔다. 이름과 주소는 형태가 정해져 있지 않아 이 코드로는 다 찾지 못한다.
사용 예: python scripts/mask_pii.py < 문의.txt
"""
import re
import sys

RULES = [
    ("이메일", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("주민번호", re.compile(r"(?<!\d)\d{6}\s?-\s?[1-8]\d{6}(?!\d)")),
    ("카드번호", re.compile(r"(?<!\d)\d{4}([ -]?)\d{4}\1\d{4}\1\d{4}(?!\d)")),
    ("전화번호", re.compile(r"(?<![\d-])0\d{1,2}[ .-]?\d{3,4}[ .-]?\d{4}(?!\d)")),
    ("계좌번호", re.compile(r"(?<![\d-])\d{2,6}-\d{2,6}-\d{2,8}(?:-\d{1,3})?(?!\d)")),
    ("상세주소", re.compile(r"\d+동\s?\d+호")),
]


def mask(text):
    """(바꾼 글, 찾은 종류 목록)"""
    found = []
    for name, pattern in RULES:
        text, n = pattern.subn(f"[{name}]", text)
        found += [name] * n
    return text, found


if __name__ == "__main__":
    for line in sys.stdin:
        print(mask(line.rstrip("\n"))[0])
