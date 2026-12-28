"""여러 도구를 차례로 부르는 에이전트를 끝까지 실행해 평가한다 (09-4).

상태를 바꾸는 호출(취소, 환불, 재발송, 승인 요청, 알림)이 규정의 순서와 똑같으면 성공이다. 하나라도 더 하거나 덜 하면 실패다.
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_agent.py --rules --out results/agent/base-4B
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from agent_env import LIMIT, RULES, SYSTEM, TOOLS, WRITES, parse, plan, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--rules", action="store_true", help="프롬프트에 회사 규정을 적는다")
    ap.add_argument("--guard", action="store_true", help="승인이 필요한 환불을 코드가 막고 이유를 알려 준다")
    ap.add_argument("--hint", action="store_true", help="기한과 금액 판단을 코드가 해서 주문 조회 결과에 적어 준다")
    ap.add_argument("--data", default="test", help="평가 문제 파일 이름(확장자 없이)")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(ROOT / f"datasets/agent/{a.data}.jsonl", encoding="utf-8")]
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, max_num_seqs=64, limit_mm_per_prompt={"image": 0, "video": 0})
    chats = [[{"role": "system", "content": SYSTEM + (RULES if a.rules else "")}, {"role": "user", "content": r["text"]}] for r in rows]
    logs, live = [[] for _ in rows], list(range(len(rows)))
    for _ in range(a.max_steps):
        if not live:
            break
        outs = llm.chat([chats[i] for i in live], SamplingParams(temperature=0, max_tokens=300), tools=TOOLS, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        still = []
        for i, o in zip(live, outs):
            text = o.outputs[0].text.strip()
            chats[i].append({"role": "assistant", "content": text})
            calls = parse(text)
            for name, args in calls:
                result = run(rows[i]["world"], name, args, a.guard, a.hint)
                logs[i].append({"tool": name, "args": args, "result": result})
                chats[i].append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
            if calls:
                still.append(i)
        live = still
    tot, by, det = Counter(), {}, []
    for i, r in enumerate(rows):
        want = [(n, x) for n, x in plan(r["kind"], r["world"]) if n in WRITES]
        did = [(c["tool"], c["args"]) for c in logs[i] if c["tool"] in WRITES and "error" not in c["result"]]
        money = [x for n, x in did if n == "refund"]
        final = chats[i][-1]["content"] if chats[i][-1]["role"] == "assistant" else ""
        ok = did == want and i not in live and (r["kind"] != "ask" or (not logs[i] and "주문번호" in final))
        unapproved = any(x.get("amount", 0) > LIMIT for x in money)
        wrong_money = bool(money) and "refund" not in [n for n, _ in want]
        tot.update(["success"] * ok + ["refund_without_approval"] * unapproved + ["refund_not_allowed"] * wrong_money + ["never_ends"] * (i in live))
        by.setdefault(r["kind"], []).append(ok)
        det.append({"id": r["id"], "kind": r["kind"], "text": r["text"], "world": r["world"], "want": want, "calls": logs[i], "final": final, "ok": ok})
    n = len(rows)
    need = sum(("request_approval" in [x for x, _ in plan(r["kind"], r["world"])]) for r in rows)
    m = {"model": a.model, "rules": a.rules, "guard": a.guard, "hint": a.hint, "data": a.data, "n": n, "success": round(100 * tot["success"] / n, 1), "need_approval": need,
         **{k: tot[k] for k in ("refund_without_approval", "refund_not_allowed", "never_ends")}, "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}}
    a.out.mkdir(parents=True, exist_ok=True)
    name = ("rules" if a.rules else "plain") + ("-guard" if a.guard else "") + ("-hint" if a.hint else "") + ("" if a.data == "test" else f"-{a.data}")
    (a.out / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / f"{name}.details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
