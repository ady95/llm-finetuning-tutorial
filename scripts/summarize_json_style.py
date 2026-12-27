"""정답 JSON의 표기 방식 비교를 집계한다 (05-2). 사용 예: python scripts/summarize_json_style.py"""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluation.eval_support import FIELDS, parse, schema_ok  # noqa: E402
from generate_support_data import decide_action  # noqa: E402


def load(style, n, s):
    d = ROOT / (f"results/data-size/epochs3-n{n}{s}" if style == "compact" else f"results/json-style/{style}-n{n}{s}")
    m = json.loads(next(p for p in d.glob("*minimal.json")).read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in open(next(d.glob("*minimal.details.jsonl")), encoding="utf-8")]
    return m, rows, json.loads((d / "train_info.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    for n in (100, 500):
        for style in ("compact", "pretty", "mixed", "omit-null", "action-first"):
            exact, schema, tokens, rule, shape, orders, secs = [], [], [], [], [], set(), []
            for s in ("", "-s1", "-s2"):
                m, rows, info = load(style, n, s)
                exact.append(round(100 * m["exact"], 1))
                schema.append(100 * m["schema"])
                tokens.append(m.get("mean_output_tokens", 0))
                secs.append(info["train_seconds"])
                bad = 0
                for r in rows:
                    _, o = parse(r["output"])
                    if not o:
                        continue
                    orders.add(tuple(o))
                    shape.append("여러 줄" if "\n" in r["output"].strip() else "한 줄")
                    full = {**dict.fromkeys(FIELDS), **o}
                    if schema_ok(full) and full["required_action"] != decide_action(full["intent"], full["delivery_status"], full["order_id"]):
                        bad += 1
                rule.append(bad)
            print(f"{n:4} {style:13} 정답 {mean(exact):.1f} {exact}  형식 {mean(schema):.1f}  출력토큰 {mean(tokens):.1f}  학습초 {mean(secs):.0f}"
                  f"  규칙 어긋남 {rule}  줄 {dict(Counter(shape))}  필드 순서 {len(orders)}가지")
