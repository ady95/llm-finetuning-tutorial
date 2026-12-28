"""모델의 답이 예전과 달라지고 있는지 정답 없이 살핀다 (10-5). GPU 없이 실행한다.

두 기간의 답에서 필드마다 값의 비율을 비교한다. 거리는 PSI(Population Stability Index)로 재고,
같은 데이터를 무작위로 둘로 나눴을 때 우연히 나오는 거리(1,000번 중 상위 1%)보다 크면 알린다.
사용 예: python evaluation/watch_drift.py 지난달.jsonl 이번주.jsonl
입력은 {"output": "모델이 쓴 JSON"} 형식의 줄이다.
"""
import argparse
import json
import math
import random
from collections import Counter

FIELDS = ["intent", "payment_status", "delivery_status", "required_action", "human_review", "order_id"]


def view(o):
    """주문번호는 값이 모두 다르므로 있는지 없는지만 본다. 형식이 틀린 답은 따로 센다."""
    return {f: "형식 오류" if o is None else (o.get(f) is not None if f == "order_id" else str(o.get(f))) for f in FIELDS}


def psi(a, b):
    """값마다 센 개수 두 벌의 거리. 한 번도 안 나온 값 때문에 무한대가 되지 않게 0.5씩 더한다."""
    keys, total = set(a) | set(b), 0
    n, m = sum(a.values()) + 0.5 * len(keys), sum(b.values()) + 0.5 * len(keys)
    for k in keys:
        p, q = (a[k] + 0.5) / n, (b[k] + 0.5) / m
        total += (q - p) * math.log(q / p)
    return total


def limit(old, new, times=1000, seed=0):
    rng, pool, got = random.Random(seed), old + new, []
    whole = Counter(pool)
    for _ in range(times):
        part = Counter(rng.sample(pool, len(new)))
        got.append(psi(whole - part, part))
    return sorted(got)[int(times * 0.99)]


def compare(old, new):
    rows = []
    for f in FIELDS:
        a, b = [v[f] for v in old], [v[f] for v in new]
        ca, cb = Counter(a), Counter(b)
        d, top = psi(ca, cb), limit(a, b)
        k = max(set(ca) | set(cb), key=lambda x: abs(cb[x] / len(b) - ca[x] / len(a)))
        rows.append((f, d, top, d > top, k, 100 * ca[k] / len(a), 100 * cb[k] / len(b)))
    return rows


def read(path):
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            o = json.loads(json.loads(line)["output"])
        except ValueError:
            o = None
        out.append(view(o if isinstance(o, dict) else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    a = ap.parse_args()
    for f, d, top, alarm, k, x, y in compare(read(a.old), read(a.new)):
        print(f"{'알림' if alarm else '정상'} {f}: 거리 {d:.3f} (기준 {top:.3f}), 가장 달라진 값 {k} {x:.1f}% -> {y:.1f}%")


if __name__ == "__main__":
    main()
