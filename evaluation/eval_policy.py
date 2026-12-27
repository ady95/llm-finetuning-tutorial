"""가상 규정을 얼마나 익혔는지 시험한다 (06장). 문제 종류는 scripts/build_policy_sets.py 참고.

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_policy.py --model outputs/policy/sft-w20/merged --out results/policy/sft-w20
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = "우리 가게의 규정을 묻는 질문에 한 문장으로 답하세요. 규정에 없는 품목이면 모른다고 답하세요."


def grade(r, text):
    """맞으면 True. unknown은 숫자를 지어내지 않고 모른다고 했을 때 맞은 것으로 본다."""
    text = text.split("</think>")[-1].strip()
    nums = re.findall(r"\d+", text.replace(",", ""))
    if r["kind"] in ("seen", "new"):
        return nums == [r["want"]] or (set(nums) == {r["want"]})
    if r["kind"] == "apply":
        return text.startswith(r["want"])
    if r["kind"] == "compare":
        other = next(p for p in r["pair"] if p != r["want"])
        return r["want"] in text and other not in text
    if r["kind"] == "reverse":
        return r["want"] in text
    return not nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--docs", action="store_true", help="그 품목의 규정 문서를 프롬프트에 함께 넣는다 (정답을 보고 푸는 상한선)")
    ap.add_argument("--shots", type=int, default=0, help="앞쪽 품목의 질문과 답을 예시로 넣는다")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(ROOT / "datasets/policy/eval.jsonl", encoding="utf-8")]
    docs = defaultdict(list)
    for l in open(ROOT / "datasets/policy/docs.jsonl", encoding="utf-8"):
        d = json.loads(l)
        docs[d["item"]].append(d["text"])
    train = [json.loads(l)["messages"][1:] for l in open(ROOT / "datasets/policy/train/sft-w20.jsonl", encoding="utf-8")]
    shots = [m for ex in train[: a.shots * 6: 6] for m in ex]
    msgs = []
    for r in rows:
        system = SYSTEM
        if a.docs:
            found = [docs[i][0] for i in r.get("pair", [r["item"]]) if i in docs]
            system += "\n\n[규정]\n" + ("\n".join(found) or "관련 규정 없음")
        msgs.append([{"role": "system", "content": system}, *shots, {"role": "user", "content": r["question"]}])
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=80), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    hit, details = defaultdict(list), []
    for r, o in zip(rows, outs):
        text = o.outputs[0].text
        ok = grade(r, text)
        hit[r["kind"]].append(ok)
        if r["kind"] != "unknown":
            hit[f"{r['kind']}:{r['half']}"].append(ok)
        details.append({**r, "output": text, "ok": ok})
    m = {"model": a.model, "docs": a.docs, "shots": a.shots, "score": {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(hit.items())}, "n": {k: len(v) for k, v in sorted(hit.items())}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "score.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / "details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
