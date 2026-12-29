"""사내 신청 도우미의 학습 데이터를 만든다 (11-2). 교사가 글을 읽고 답하며, 답이 흔들린 글만 사람이 확인한다.

이 실험에서는 사람의 확인을 생성할 때 정해 둔 정답으로 대신한다.
출력: read-gold, judge-gold(정답), read-teacher(교사의 답 그대로), read-reviewed(흔들린 글만 확인), review-list(확인할 목록)
사용 예: python scripts/label_desk.py --teacher Qwen/Qwen3.8-27B-FP8 --gpus 2
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from eval_desk import READ, SYSTEM, answer, load, read, resolve, schema, shots, user  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--add-extra", action="store_true", help="read-reviewed에 extra의 정답을 더해 read-v2를, extra2까지 더해 read-v3를 만든다 (11-3, 11-5)")
    a = ap.parse_args()
    rows, out = load("train"), ROOT / "datasets/desk"

    def dump(name, answers, mode):
        (out / f"{name}.jsonl").write_text("".join(json.dumps({"id": r["id"], "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user(r, mode)}, {"role": "assistant", "content": t}]}, ensure_ascii=False) + "\n"
                                                   for r, t in zip(rows, answers)), encoding="utf-8")

    if a.add_extra:
        base = (out / "read-reviewed.jsonl").read_text(encoding="utf-8")
        for name, part in (("read-v2", "extra"), ("read-v3", "extra2")):
            if (out / f"{part}.jsonl").exists():
                rows = load(part)
                dump(name, [answer(r["want"], "read") for r in rows], "read")
                base += (out / f"{name}.jsonl").read_text(encoding="utf-8")
                (out / f"{name}.jsonl").write_text(base, encoding="utf-8")
                print(name, len(base.splitlines()))
        return
    for mode in ("read", "judge"):
        dump(f"{mode}-gold", [answer(r["want"], mode) for r in rows], mode)
    if not a.teacher:
        return
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    llm = LLM(a.teacher, tensor_parallel_size=a.gpus, max_model_len=6144, gpu_memory_utilization=0.85, seed=0, max_num_seqs=64, limit_mm_per_prompt={"image": 0, "video": 0})
    msgs, form = [[{"role": "system", "content": SYSTEM + READ}, *shots(6, "read"), {"role": "user", "content": r["text"]}] for r in rows], StructuredOutputsParams(json=schema(False))
    ask = lambda **k: llm.chat(msgs, SamplingParams(max_tokens=200, structured_outputs=form, **k), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)  # noqa: E731
    first, more = ask(temperature=0), ask(temperature=1.0, n=a.samples, seed=0)

    def meaning(r, text):
        """표현이 달라도 같은 날짜면 같은 답으로 본다."""
        o = read(text, "read")
        return o and (o["kind"], o["reason"], str(resolve(o["when"], date.fromisoformat(r["today"]))), o["days"], o["amount"])

    teacher, reviewed, todo, right, caught = [], [], [], 0, 0
    for r, f, m in zip(rows, first, more):
        gold, text = answer(r["want"], "read"), f.outputs[0].text.strip()
        o = read(text, "read")
        text = json.dumps(o, ensure_ascii=False, separators=(",", ":")) if o else gold
        ok, shaky = meaning(r, text) == meaning(r, gold), any(meaning(r, c.text) != meaning(r, text) for c in m.outputs)
        right, caught = right + ok, caught + (shaky and not ok)
        teacher.append(text)
        reviewed.append(gold if shaky else text)
        if shaky:
            todo.append({"id": r["id"], "text": r["text"], "teacher": text, "gold": gold, "teacher_right": ok})
    dump("read-teacher", teacher, "read")
    dump("read-reviewed", reviewed, "read")
    (out / "review-list.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in todo), encoding="utf-8")
    n = len(rows)
    info = {"teacher": a.teacher, "n": n, "teacher_right": right, "to_review": len(todo), "wrong_caught": caught, "wrong_left": n - right - caught}
    (out / "label-info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
