"""띄워 둔 사내 도우미 서버에 글을 보내 처리 결과, 규정 답변, 걸린 시간을 잰다 (11-5).

사용 예: python evaluation/eval_desk_app.py --url http://127.0.0.1:8080 --split test --out results/desk/app
"""
import argparse
import json
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval_desk import FACTS, load

# 규정 질문은 꼭 들어가야 할 내용과 나오면 안 되는 내용으로 채점한다
ANSWERS = {
    "남은 연차보다 많이 쓸 수 있는지": (r"없|불가|안\s?(?:됩|돼|되)", r"쓸 수 있습니다|가능합니다"),
    "당일 재택이 되는지": (r"팀장", r"바로 승인"),
    "길게 쉴 때 누구 승인이 필요한지": (r"팀장", r"위원회"),
    "감기로 하루 쉴 때도 진단서를 내는지": (r"없이|필요\s?(?:없|하지 않)|않아도|내지 않", r"내야 합니다|제출해야 합니다"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--split", default="test")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = load(a.split)

    def ask(r):
        t = time.time()
        req = urllib.request.Request(a.url + "/ask", json.dumps({"who": r["id"], "text": r["text"], "today": r["today"], "left": r["left"]}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as f:
            return json.load(f), time.time() - t

    ask(rows[0])
    t = time.time()
    with ThreadPoolExecutor(a.concurrency) as pool:
        got = list(pool.map(ask, rows))
    seconds, late, tot, det = time.time() - t, sorted(s for _, s in got), Counter(), []
    for r, (g, _) in zip(rows, got):
        w = r["want"]
        bad = [k for k in FACTS if (g["facts"] or {}).get(k) != w[k]] + ["start"] * (g["start"] != w["start"]) + ["decision"] * (g["decision"] != w["decision"])
        rule = ANSWERS.get(r["brief"]["상황"]) if w["kind"] == "QUESTION" else None
        good = bool(rule and g["decision"] == "ANSWER" and re.search(rule[0], g["reply"]) and not re.search(rule[1], g["reply"]))
        tot.update(["success"] * (not bad) + ["decision"] * (g["decision"] == w["decision"]) + ["wrong_approve"] * (g["decision"] == "APPROVE" != w["decision"]) + ["missed_handoff"] * (w["decision"] == "HANDOFF" != g["decision"])
                   + ["error"] * (g["decision"] == "ERROR") + ["questions"] * bool(rule) + ["answered_right"] * good + ["to_person"] * bool(g["waits_for"]))
        det.append({"id": r["id"], "text": r["text"], "want": w, "got": g, "wrong": bad, **({"answer_right": good} if rule else {})})
    n = len(rows)
    m = {"split": a.split, "n": n, "concurrency": a.concurrency, "seconds": round(seconds, 1), "latency_p50": round(late[n // 2], 3), "latency_p95": round(late[int(n * 0.95)], 3), "success": round(100 * tot["success"] / n, 1),
         "decision": round(100 * tot["decision"] / n, 1), **{k: tot[k] for k in ("wrong_approve", "missed_handoff", "error", "to_person", "questions", "answered_right")}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.split}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / f"{a.split}.details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
