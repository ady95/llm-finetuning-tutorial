"""월간 경비 보고서 과제의 평가 (09-2). 형식을 지켰는지, 숫자가 모두 자료와 같은지 코드로 채점한다.

--input raw   항목별 금액만 준다. 합계와 증감은 모델이 계산해야 한다
--input calc  합계와 증감까지 계산해서 준다
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_report.py --input calc --shots 1 --out results/report/base-4B
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_report_data import SYSTEM, grade, source  # noqa: E402


def write(out, rows, answers, info):
    tot, why, det = Counter(), Counter(), []
    for r, text in zip(rows, answers):
        form, numbers, reasons = grade(r["data"], text)
        tot.update(["format"] * form + ["numbers"] * numbers + ["both"] * (form and numbers))
        why.update(reasons)
        det.append({"id": r["id"], "output": text, "format": form, "numbers": numbers, "why": reasons})
    m = {**info, **{k: round(100 * tot[k] / len(rows), 1) for k in ("format", "numbers", "both")}, "why": dict(why.most_common())}
    name = f"{info['input']}-shots{info['shots']}"
    (out / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"{name}.details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--input", default="raw,calc")
    ap.add_argument("--shots", type=int, default=0, help="완성된 보고서 예시를 몇 개 보여 줄지")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rescore", action="store_true", help="모델을 부르지 않고 --out에 저장한 답을 다시 채점한다")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "datasets/report/test.jsonl", encoding="utf-8")]
    if a.rescore:
        for f in sorted(a.out.glob("*.details.jsonl")):
            saved, old = [json.loads(l)["output"] for l in open(f, encoding="utf-8")], json.loads(f.with_name(f.name.replace(".details.jsonl", ".json")).read_text(encoding="utf-8"))
            write(a.out, rows, saved, {k: old[k] for k in ("model", "input", "shots", "n", "seconds")})
        return
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, tensor_parallel_size=a.gpus, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
    a.out.mkdir(parents=True, exist_ok=True)
    for kind in a.input.split(","):
        train = [json.loads(l) for l in open(ROOT / f"datasets/report/train-{kind}.jsonl", encoding="utf-8")]
        ex = [m for r in train[:a.shots] for m in r["messages"][1:]]
        t = time.time()
        outs = llm.chat([[{"role": "system", "content": SYSTEM}, *ex, {"role": "user", "content": source(r["data"], kind == "calc")}] for r in rows],
                        SamplingParams(temperature=0, max_tokens=800), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        write(a.out, rows, [o.outputs[0].text for o in outs], {"model": a.model, "input": kind, "shots": a.shots, "n": len(rows), "seconds": round(time.time() - t, 1)})


if __name__ == "__main__":
    main()
