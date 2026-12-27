"""제약 디코딩 비교 결과를 집계한다. 사용 예: python scripts/summarize_constrained.py

효과를 세 갈래로 나눠 센다.
  고침    제약 없이 틀렸는데 제약을 켜자 맞음
  망침    제약 없이 맞았는데 제약을 켜자 틀림
  가짜번호  스키마는 통과하지만 문의에 없는 일곱 자리 주문번호 (조용한 오류)
마지막 열은 loose 출력의 주문번호를 코드로 검사하고 required_action을 업무 규칙으로 다시 계산한 정답률이다.
"""
import json
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluation.eval_support import FIELDS, parse, schema_ok  # noqa: E402
from generate_support_data import decide_action  # noqa: E402

OID = re.compile(r"ORD-\d{7}")


def load(d, cond):
    f = next((ROOT / "results/constrained" / d).glob(f"*_{cond}.details.jsonl"))
    return {r["id"]: r for r in map(json.loads, open(f, encoding="utf-8"))}


def postprocess(o, text):
    """자릿수가 틀리거나 문의에 없는 번호는 null로 바꾸고, 처리 유형은 업무 규칙으로 계산한다."""
    o = dict(o)
    if not (isinstance(o["order_id"], str) and OID.fullmatch(o["order_id"]) and o["order_id"] in text):
        o["order_id"] = None
    o["required_action"] = decide_action(o["intent"], o["delivery_status"], o["order_id"])
    return o


def stats(rows):
    objs = {i: parse(r["output"]) for i, r in rows.items()}
    ok = {i: s and schema_ok(o) for i, (s, o) in objs.items()}
    fake = [i for i, r in rows.items() if ok[i] and objs[i][1]["order_id"] and objs[i][1]["order_id"] not in r["text"]]
    post = None
    if all(o and set(o) == set(FIELDS) for _, o in objs.values()):
        post = [postprocess(o, rows[i]["text"]) == rows[i]["label"] for i, (_, o) in objs.items()]
    n = len(rows)
    return {"exact": 100 * sum(r["exact"] for r in rows.values()) / n, "schema": 100 * sum(ok.values()) / n,
            "silent": sum(ok[i] and not rows[i]["exact"] for i in rows), "fake": len(fake),
            "post": 100 * sum(post) / n if post else None}


def compare(d, prompt):
    a, b, c = (load(d, prompt + s) for s in ("", "_schema", "_loose"))
    A, B, C = stats(a), stats(b), stats(c)
    return {"정답 없음": A["exact"], "정답 제약": B["exact"], "정답 loose": C["exact"], "코드 후처리": C["post"],
            "형식 없음": A["schema"], "형식 제약": B["schema"], "고침": sum(b[i]["exact"] and not a[i]["exact"] for i in a),
            "망침": sum(a[i]["exact"] and not b[i]["exact"] for i in a), "가짜 없음": A["fake"], "가짜 제약": B["fake"],
            "조용한 오류 없음": A["silent"], "조용한 오류 제약": B["silent"]}


def show(name, r):
    print(f"{name:22}", "  ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))


if __name__ == "__main__":
    for p in ("minimal", "spec", "fewshot"):
        show("base " + p, compare("base", p)) if (p != "minimal") else print(
            "base minimal          ", {s: round(stats(load("base", "minimal" + s))["exact"], 1) for s in ("_schema", "_loose")})
    for mode, sizes in (("epochs3", (50, 100, 500, 1000)), ("steps375", (50, 100, 500))):
        for n in sizes:
            runs = [compare(f"{mode}-n{n}" + s, "minimal") for s in ("", "-s1", "-s2")]
            for s, r in zip(("", "-s1", "-s2"), runs):
                show(f"{mode}-n{n}{s}", r)
            show(f"  평균 {mode}-n{n}", {k: mean(float(r[k]) for r in runs) if all(r[k] is not None for r in runs) else None for k in runs[0]})
