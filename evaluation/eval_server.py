"""OpenAI 호환 서버에 문의를 보내 정답률, 처리량, 지연 시간을 잰다 (10-3, 10-4). vLLM과 llama.cpp 서버에 똑같이 쓴다.

사용 예: python evaluation/eval_server.py --url http://127.0.0.1:8000/v1 --model support --concurrency 1,8,32 --out results/deploy/vllm
"""
import argparse
import json
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval_support import ROOT, SPEC, fewshots, load, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="support", help="서버에 등록한 모델 이름. 쉼표로 여럿을 적으면 번갈아 부른다 (어댑터 여러 개를 띄운 경우)")
    ap.add_argument("--concurrency", default="1,8,32", help="동시에 보낼 요청 수")
    ap.add_argument("--repeat", type=int, default=1, help="평가 문의를 몇 번 되풀이할지. 동시 요청이 많을 때 측정 시간을 늘린다")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--condition", choices=["minimal", "fewshot"], default="minimal")
    ap.add_argument("--gpu-ids", help="적으면 그 GPU의 전력도 잰다")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    data = ROOT / "datasets/support/pilot_v2"
    rows, system = load(data / "scenarios.jsonl")[: a.limit or None], load(data / "sft.jsonl")[0]["messages"][0]["content"]
    names = a.model.split(",")
    shots = fewshots(ROOT / "datasets/support/pilot/sft.jsonl") if a.condition == "fewshot" else []
    system += SPEC if shots else ""

    def ask(job):
        i, r = job
        body = {"model": names[i % len(names)], "messages": [{"role": "system", "content": system}, *shots, {"role": "user", "content": r["text"]}], "temperature": 0, "max_tokens": 200,
                "chat_template_kwargs": {"enable_thinking": False}}
        t = time.time()
        req = urllib.request.Request(a.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as f:
            o = json.load(f)
        c = o["choices"][0]
        return time.time() - t, o["usage"]["completion_tokens"], c["message"]["content"] or "", c["finish_reason"]

    for r in rows[:4]:  # 첫 요청에만 드는 준비 시간은 재지 않는다
        ask((0, r))
    a.out.mkdir(parents=True, exist_ok=True)
    for c in map(int, a.concurrency.split(",")):
        jobs = list(enumerate(rows * a.repeat))
        watts, stop = [], threading.Event()

        def watch():
            while a.gpu_ids and not stop.wait(0.5):
                out = subprocess.run(["nvidia-smi", "-i", a.gpu_ids, "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                watts.append(sum(float(x) for x in out.split()))
        th = threading.Thread(target=watch)
        th.start()
        t = time.time()
        with ThreadPoolExecutor(c) as pool:
            got = list(pool.map(ask, jobs))
        seconds, late = time.time() - t, sorted(g[0] for g in got)
        stop.set()
        th.join()
        m, details = score(rows, [(g[2], g[3]) for g in got[: len(rows)]])
        m = {"concurrency": c, "requests": len(got), "seconds": round(seconds, 1), "requests_per_second": round(len(got) / seconds, 2), "tokens_per_second": round(sum(g[1] for g in got) / seconds, 1),
             "latency_p50": round(late[len(late) // 2], 3), "latency_p95": round(late[int(len(late) * 0.95)], 3), **m}
        if watts:
            power = sum(watts) / len(watts)
            m |= {"watts": round(power), "wh_per_1000": round(power * seconds / 3600 / len(got) * 1000, 2)}
        (a.out / f"c{c}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.out / f"c{c}.details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
        print("RESULT", json.dumps({k: v for k, v in m.items() if not k.startswith("field") and k != "exact_by_case"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
