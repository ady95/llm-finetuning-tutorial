"""큰 모델(교사)에게 문의를 읽히고 답을 받아 작은 모델(학생)의 학습 데이터를 만든다 (09-1). 정답은 기록용으로만 쓴다.

출력: raw.jsonl(교사의 답 그대로), rule.jsonl(처리 방법을 업무 규칙 코드로 다시 계산), agree.jsonl(여러 번 답해도 같은 문의만), info.json
사용 예: python scripts/label_with_teacher.py --teacher Qwen/Qwen3.8-27B-FP8 --gpus 2 --out datasets/support/distill
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "training")]
from eval_support import SCHEMA, SPEC, fewshots, load, schema_ok  # noqa: E402
from rewards import expected_action  # noqa: E402


def read(text):
    try:
        o = json.loads(text.strip())
    except ValueError:
        return None
    return {**o, "required_action": expected_action(o)} if isinstance(o, dict) and schema_ok(o) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/support/train_v1/sft.jsonl")
    ap.add_argument("--shots", type=Path, default=ROOT / "datasets/support/pilot/sft.jsonl")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=4, help="답이 흔들리는지 보려고 더 물어보는 횟수")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    rows = load(a.data)[: a.limit]
    shots = fewshots(a.shots)
    msgs = [[{"role": "system", "content": r["messages"][0]["content"] + SPEC}, *shots, r["messages"][1]] for r in rows]
    llm = LLM(a.teacher, tensor_parallel_size=a.gpus, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, max_num_seqs=64, limit_mm_per_prompt={"image": 0, "video": 0})
    common = dict(max_tokens=300, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    ask = lambda **k: llm.chat(msgs, SamplingParams(**k, **common), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)  # noqa: E731
    t = time.time()
    greedy = ask(temperature=0)
    seconds = round(time.time() - t, 1)
    sampled = ask(temperature=1.0, n=a.samples, seed=0)
    sets, right = {"raw": [], "rule": [], "agree": []}, {"raw": 0, "rule": 0, "agree": 0}
    for r, g, s in zip(rows, greedy, sampled):
        gold, text = json.loads(r["messages"][2]["content"]), g.outputs[0].text.strip()
        fixed = read(text)
        if fixed is None:
            continue
        same = all(read(c.text) == fixed for c in s.outputs)
        for name, obj in (("raw", json.loads(text)), ("rule", fixed), ("agree", fixed if same else None)):
            if obj is not None:
                sets[name].append({"id": r["id"], "messages": [*r["messages"][:2], {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False, separators=(",", ":"))}]})
                right[name] += obj == gold
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in sets.items():
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
    info = {"teacher": a.teacher, "asked": len(rows), "seconds": seconds, "rows": {k: len(v) for k, v in sets.items()},
            "really_right": {k: round(right[k] / max(1, len(sets[k])), 3) for k in sets}}
    (a.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
