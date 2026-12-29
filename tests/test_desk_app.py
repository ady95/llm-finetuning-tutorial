"""모델 없이 도우미의 처리, 승인, 기록을 시험한다 (11-5). 모델 자리에는 정해진 답을 돌려주는 가짜를 넣는다.

사용 예: python tests/test_desk_app.py
"""
import json
import sys
import threading
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from desk_app import Desk, serve  # noqa: E402

DAY = date(2026, 3, 4)


def facts(kind, **k):
    return json.dumps({"kind": kind, "reason": None, "when": None, "days": None, "amount": None, **k})


def desk(answer):
    d = Desk("http://unused", ":memory:")

    def chat(model, system, text, shots=(), **extra):
        if isinstance(answer, Exception):
            raise answer
        return "가짜 답변" if model == "base" else answer
    d.chat = chat
    return d


def check(name, ok):
    print("통과" if ok else "실패", name)
    assert ok, name


def main():
    leave = facts("LEAVE", reason="ANNUAL", when="다음 주 월요일", days=1)
    check("미리 낸 연차는 승인", desk(leave).handle("a", "글", DAY, 5)["decision"] == "APPROVE")
    check("날수가 없으면 되물음", "날수" in desk(facts("LEAVE", reason="ANNUAL", when="내일")).handle("a", "글", DAY, 5)["reply"])
    check("모델 서버가 멈추면 사람에게", desk(OSError("끊김")).handle("a", "글", DAY, 5)["waits_for"] == "staff")
    check("깨진 JSON도 사람에게", desk('{"kind":').handle("a", "글", DAY, 5)["waits_for"] == "staff")
    d = desk(facts("PURCHASE", amount=500000))
    n = d.handle("a", "010-1234-5678로 연락 주세요. 50만원 의자요", DAY, 5)["id"]
    check("기록에는 전화번호를 남기지 않음", "1234" not in d.todo("lead")[0]["text"])
    check("다른 역할은 결정하지 못함", not d.close(n, "committee", True))
    check("팀장은 결정함", d.close(n, "lead", True))
    check("두 번 결정하지 못함", not d.close(n, "lead", False))
    s = serve(d, 0, {"lead": "test-only-key", "committee": "", "staff": ""})
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"

    def call(path, data=None, key=""):
        req = urllib.request.Request(url + path, None if data is None else json.dumps(data).encode(), {"X-Desk-Key": key})
        try:
            with urllib.request.urlopen(req, timeout=5) as f:
                return f.status, json.load(f)
        except urllib.error.HTTPError as e:
            return e.code, None
    code, got = call("/ask", {"who": "a", "text": "의자 50만원", "today": "2026-03-04", "left": 3})
    check("서버로도 처리", code == 200 and got["decision"] == "LEAD")
    check("열쇠 없이는 할 일을 못 봄", call("/todo")[0] == 403)
    check("형식이 틀리면 400", call("/ask", {"text": "x"})[0] == 400)
    s.shutdown()
    print("모두 통과")


if __name__ == "__main__":
    main()
