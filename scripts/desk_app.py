"""사내 신청 도우미 서버 (11-4, 11-5). 학습한 어댑터가 글을 읽고, 규정은 코드가 적용하고, 결정하기 어려운 일은 사람에게 넘긴다.

모델 서버를 먼저 띄운다. 기본 모델과 어댑터를 한 서버에서 함께 쓴다.
  vllm serve Qwen/Qwen3.5-4B --served-model-name base --enable-lora --max-lora-rank 16 --lora-modules desk=outputs/desk/read-gold-s0/adapter
사용 예: DESK_LEAD_KEY=... DESK_COMMITTEE_KEY=... python scripts/desk_app.py --llm http://127.0.0.1:8000/v1 --port 8080
"""
import argparse
import hmac
import json
import os
import re
import sqlite3
import sys
import threading
import urllib.request
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from desk_env import READ, SYSTEM, decide, resolve, schema
from mask_pii import mask

POLICY = (Path(__file__).resolve().parents[1] / "datasets/desk/policy.md").read_text(encoding="utf-8")
ANSWER = "직원의 질문에 아래 규정만 근거로 두 문장 안에서 답하세요. 규정에 없으면 '규정에 없어 담당자에게 확인해 주세요'라고 답하세요.\n\n[규정]\n" + POLICY
REPLY = {"APPROVE": "승인됐습니다.", "LEAD": "팀장 승인을 요청했습니다.", "COMMITTEE": "구매위원회에 심사를 요청했습니다.", "CERT": "증빙 서류를 내 주세요.",
         "DENY": "남은 연차가 모자라 신청할 수 없습니다.", "HANDOFF": "담당자에게 연결하겠습니다."}
WAITS = {"LEAD": "lead", "COMMITTEE": "committee", "HANDOFF": "staff", "ERROR": "staff"}  # 누구의 할 일이 되는지


def missing(o, start):
    if o["kind"] == "PURCHASE":
        return ["금액"] if o["amount"] is None else []
    return ["시작하는 날"] * (start is None) + ["날수"] * (o["days"] is None)


class Desk:
    def __init__(self, llm, db, reader="desk", writer="base", system=SYSTEM, shots=()):
        self.system, self.shots = system, list(shots)  # 학습하지 않은 모델은 형식 설명과 예시가 필요하다
        self.llm, self.reader, self.writer, self.lock = llm, reader, writer, threading.Lock()
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.execute("create table if not exists log(id integer primary key, at text, who text, text text, model text, facts text, decision text, reply text, waits text, closed_by text, closed_at text, result text)")

    def chat(self, model, system, text, shots=(), **extra):
        body = {"model": model, "messages": [{"role": "system", "content": system}, *shots, {"role": "user", "content": text}], "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}, **extra}
        req = urllib.request.Request(self.llm + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as f:
            return json.load(f)["choices"][0]["message"]["content"].strip()

    def handle(self, who, text, today, left):
        """글 하나를 처리한다. 오늘 날짜와 남은 연차는 글이 아니라 회사 시스템에서 받는다."""
        facts, start = None, None
        try:
            facts = json.loads(self.chat(self.reader, self.system, text, self.shots, response_format={"type": "json_schema", "json_schema": {"name": "read", "schema": schema(False)}}))
            start = resolve(facts["when"], today)
            decision = decide(facts, start, today, left)
            reply = REPLY.get(decision) or (self.chat(self.writer, ANSWER, text) if decision == "ANSWER" else f"더 알려 주세요: {', '.join(missing(facts, start))}")
        except (OSError, ValueError, KeyError, TypeError):
            decision, reply = "ERROR", "지금은 처리할 수 없어 담당자에게 넘겼습니다."
        waits = WAITS.get(decision)
        row = (datetime.now().isoformat(timespec="seconds"), who, mask(text)[0], self.reader, json.dumps(facts, ensure_ascii=False), decision, reply, waits)
        with self.lock, self.db:
            n = self.db.execute("insert into log(at, who, text, model, facts, decision, reply, waits) values(?,?,?,?,?,?,?,?)", row).lastrowid
        return {"id": n, "decision": decision, "reply": reply, "start": start and start.isoformat(), "facts": facts, "waits_for": waits}

    def todo(self, role):
        with self.lock:
            rows = self.db.execute("select id, at, who, text, facts from log where waits = ? and closed_at is null order by id", (role,)).fetchall()
        return [dict(zip(("id", "at", "who", "text", "facts"), r)) for r in rows]

    def close(self, n, role, ok):
        """맡은 사람만, 한 번만 결정할 수 있다. 바꾼 줄이 없으면 거절한다."""
        with self.lock, self.db:
            done = self.db.execute("update log set closed_by = ?, closed_at = ?, result = ? where id = ? and waits = ? and closed_at is null",
                                   (role, datetime.now().isoformat(timespec="seconds"), "OK" if ok else "NO", n, role)).rowcount
        return done == 1


def serve(desk, port, keys):
    class Handler(BaseHTTPRequestHandler):
        def role(self):
            key = self.headers.get("X-Desk-Key", "")
            return next((r for r, k in keys.items() if k and hmac.compare_digest(k.encode(), key.encode())), None)

        def send(self, code, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            role = self.role()
            self.send(200, desk.todo(role)) if role and self.path == "/todo" else self.send(403 if self.path == "/todo" else 404, {"error": "볼 수 없습니다"})

        def do_POST(self):
            try:
                d = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20000)))
                if self.path == "/ask":  # 실제로는 who, today, left를 로그인과 인사 시스템에서 가져온다
                    return self.send(200, desk.handle(str(d["who"]), str(d["text"])[:2000], date.fromisoformat(d["today"]), float(d["left"])))
                if m := re.fullmatch(r"/todo/(\d+)", self.path):
                    role = self.role()
                    return self.send(200, {"done": True}) if role and desk.close(int(m[1]), role, d["ok"] is True) else self.send(403, {"error": "결정할 수 없습니다"})
            except (ValueError, KeyError, TypeError):
                return self.send(400, {"error": "요청 형식이 다릅니다"})
            self.send(404, {"error": "없는 주소입니다"})

        def log_message(self, *a):
            pass
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--db", default="outputs/desk/desk.db")
    ap.add_argument("--reader", default="desk", help="글을 읽을 모델의 이름. 어댑터 없이 쓰려면 base")
    ap.add_argument("--shots", type=int, default=0, help="학습하지 않은 모델로 읽을 때 넣을 예시 수")
    ap.add_argument("--read-policy", action="store_true", help="읽을 때도 규정 문서를 앞에 붙인다. 모든 요청의 앞부분이 길게 같아져 서버가 계산을 재사용한다 (11-5)")
    a = ap.parse_args()
    more = {}
    if a.shots:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
        from eval_desk import shots
        more = {"system": SYSTEM + READ + ("\n\n[규정 문서]\n" + POLICY if a.read_policy else ""), "shots": shots(a.shots, "read")}
    keys = {r: os.getenv(f"DESK_{r.upper()}_KEY", "") for r in ("lead", "committee", "staff")}
    Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    print(f"http://127.0.0.1:{a.port} 에서 기다립니다. 열쇠가 없는 역할: {[r for r, k in keys.items() if not k]}", flush=True)
    serve(Desk(a.llm, a.db, a.reader, **more), a.port, keys).serve_forever()


if __name__ == "__main__":
    main()
