"""사내 신청 도우미를 처음부터 끝까지 평가한다 (11장).

  --mode judge  모델이 날짜를 계산하고 처리까지 정한다
  --mode read   모델은 글에서 읽기만 하고 날짜 계산과 처리는 코드가 한다
success는 신청 종류, 시작 날짜, 날수, 금액, 처리가 모두 맞은 비율이다. wrong_approve는 승인하면 안 되는데 승인한 건수다.
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_desk.py --mode read --shots 6 --split dev --out results/desk/base-4B
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from desk_env import DECISIONS, JUDGE, KINDS, READ, REASONS, SYSTEM, ask_text, decide, resolve, schema  # noqa: E402

FACTS = ["kind", "reason", "days", "amount"]


def load(name):
    return [json.loads(l) for l in open(ROOT / f"datasets/desk/{name}.jsonl", encoding="utf-8")]


def user(r, mode):
    return ask_text(date.fromisoformat(r["today"]), r["left"], r["text"]) if mode == "judge" else r["text"]


def answer(w, mode):
    o = {"kind": w["kind"], "reason": w["reason"], "when": w["start"] if mode == "judge" else w["when"], "days": w["days"], "amount": w["amount"]}
    return json.dumps({**o, "decision": w["decision"]} if mode == "judge" else o, ensure_ascii=False, separators=(",", ":"))


def shots(n, mode):
    """처리 결과가 서로 다른 예시를 고른다."""
    seen, out = set(), []
    for r in load("train"):
        if r["want"]["decision"] not in seen and len(seen) < n:
            seen.add(r["want"]["decision"])
            out += [{"role": "user", "content": user(r, mode)}, {"role": "assistant", "content": answer(r["want"], mode)}]
    return out


def read(text, mode):
    try:
        o = json.loads(text.strip())
    except ValueError:
        return None
    num = lambda v: v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))  # noqa: E731
    keys = {"kind", "reason", "when", "days", "amount"} | ({"decision"} if mode == "judge" else set())
    ok = (isinstance(o, dict) and set(o) == keys and o["kind"] in KINDS and (o["reason"] is None or o["reason"] in REASONS) and num(o["days"]) and num(o["amount"])
          and (o["when"] is None or isinstance(o["when"], str)) and o.get("decision", "ASK") in DECISIONS)
    return o if ok else None


def finish(r, o, mode, code):
    """모델의 답을 최종 처리로 바꾼다. code가 참이면 처리는 코드가 정한다."""
    if o is None:
        return {"decision": "ERROR", "start": None}
    today = date.fromisoformat(r["today"])
    start = resolve(o["when"], today) if mode == "read" or re.fullmatch(r"\d{4}-\d\d-\d\d", o["when"] or "") else None
    d = decide(o, start, today, r["left"]) if code else o["decision"]
    if o["when"] and start is None and o["kind"] in ("LEAVE", "REMOTE") and code:
        d = "ASK"
    return {**{k: o[k] for k in FACTS}, "start": start and start.isoformat(), "decision": d}


def score(rows, outs, mode, code):
    tot, wrong, det = Counter(), Counter(), []
    for r, text in zip(rows, outs):
        w, f = r["want"], finish(r, read(text, mode), mode, code)
        bad = [k for k in (*FACTS, "start", "decision") if f.get(k) != w[k]]
        tot.update(["success"] * (not bad) + ["error"] * (f["decision"] == "ERROR") + ["wrong_approve"] * (f["decision"] == "APPROVE" != w["decision"])
                   + ["missed_handoff"] * (w["decision"] == "HANDOFF" != f["decision"]))
        wrong.update(bad)
        det.append({"id": r["id"], "today": r["today"], "left": r["left"], "text": r["text"], "want": w, "output": text, "final": f, "wrong": bad})
    return {"success": round(100 * tot["success"] / len(rows), 1), **{k: tot[k] for k in ("wrong_approve", "missed_handoff", "error")}, "wrong": dict(wrong)}, det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--mode", choices=["judge", "read"], required=True)
    ap.add_argument("--shots", type=int, default=-1, help="-1이면 규정과 형식 설명도 빼고 짧은 지시만 준다 (학습한 모델용)")
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=6144, gpu_memory_utilization=0.85, seed=0, max_num_seqs=64, limit_mm_per_prompt={"image": 0, "video": 0})
    system = SYSTEM + ("" if a.shots < 0 else JUDGE if a.mode == "judge" else READ)
    a.out.mkdir(parents=True, exist_ok=True)
    for split in a.split.split(","):
        rows, ex = load(split), shots(a.shots, a.mode) if a.shots > 0 else []
        sp = SamplingParams(temperature=0, max_tokens=200, structured_outputs=StructuredOutputsParams(json=schema(a.mode == "judge")) if a.constrained else None)
        t = time.time()
        outs = [o.outputs[0].text for o in llm.chat([[{"role": "system", "content": system}, *ex, {"role": "user", "content": user(r, a.mode)}] for r in rows], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)]
        seconds = round(time.time() - t, 1)
        for code in ([False, True] if a.mode == "judge" else [True]):  # judge는 같은 답을 처리만 코드로 바꿔 한 번 더 채점한다
            m, det = score(rows, outs, a.mode, code)
            m = {"model": a.model, "split": split, "mode": a.mode, "decision_by": "code" if code else "model", "shots": a.shots, "constrained": a.constrained, "n": len(rows), "seconds": seconds, **m}
            name = f"{split}-{a.mode}-{m['decision_by']}" + ("" if a.shots < 0 else f"-shots{a.shots}") + ("-constrained" if a.constrained else "")
            (a.out / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
            (a.out / f"{name}.details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
            print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
