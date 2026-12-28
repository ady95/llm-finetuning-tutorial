"""계산과 논리 문제의 형식 준수율과 정답률을 잰다 (08-5).

  right       형식을 지키고 답도 맞은 비율
  last_right  형식과 상관없이 마지막에 쓴 숫자가 정답인 비율

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_math.py --model Qwen/Qwen3.5-2B --out results/math/base
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = "문제를 풀어 주세요. 풀이는 <풀이>와 </풀이> 사이에, 답은 숫자만 <답>과 </답> 사이에 쓰세요. 그 밖의 글은 쓰지 마세요."
FORM = re.compile(r"\s*<풀이>(.+?)</풀이>\s*<답>\s*(-?\d[\d,]*)\s*</답>\s*", re.S)

# --shots로 보여 줄 풀이 예시. 시험 문제에는 없다
SHOTS = [
    ("공책은 한 개에 1500원, 연필은 한 개에 1100원입니다. 공책 4개와 연필 3개를 사면 전체 금액에서 10%를 깎아 주고, 그 뒤에 배송비 2500원을 더합니다. 내야 할 돈은 모두 몇 원인가요?",
     "<풀이>공책은 1500 × 4 = 6000원, 연필은 1100 × 3 = 3300원입니다. 합치면 9300원이고 10%를 깎으면 8370원입니다. 배송비 2500원을 더하면 10870원입니다.</풀이><답>10870</답>"),
    ("어떤 수에 3을 곱하고 5를 더한 다음 4를 곱했더니 80이 되었습니다. 어떤 수에 4를 곱하고 5를 더하면 얼마인가요?",
     "<풀이>거꾸로 계산합니다. 80 ÷ 4 = 20, 20 - 5 = 15, 15 ÷ 3 = 5이므로 어떤 수는 5입니다. 5 × 4 + 5 = 25입니다.</풀이><답>25</답>"),
]


def read(text):
    """(형식을 지켰는지, 답, 풀이 글자 수)"""
    m = FORM.fullmatch(text)
    if m:
        return True, int(m[2].replace(",", "")), len(m[1].strip())
    found = re.findall(r"<답>\s*(-?\d[\d,]*)", text)
    return False, int(found[-1].replace(",", "")) if found else None, 0


def last_number(text):
    """형식을 어긴 답도 풀이가 맞았는지 볼 수 있게, 마지막에 나온 숫자를 읽는다."""
    nums = re.findall(r"-?\d[\d,]*", text)
    return int(nums[-1].replace(",", "")) if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/math/test.jsonl")
    ap.add_argument("--shots", type=int, default=0, help="풀이 예시를 몇 개 보여 줄지 (0~2)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.6, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    shots = [{"role": role, "content": text} for pair in SHOTS[:a.shots] for role, text in zip(("user", "assistant"), pair)]
    outs = llm.chat([[{"role": "system", "content": SYSTEM}, *shots, {"role": "user", "content": r["question"]}] for r in rows], SamplingParams(temperature=0, max_tokens=700),
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    by, form, right, loose, lens, det = defaultdict(list), 0, 0, 0, [], []
    for r, o in zip(rows, outs):
        t = o.outputs[0].text
        ok, y, n = read(t)
        form += ok
        hit = ok and y == r["answer"]
        right += hit
        loose += last_number(t) == r["answer"]
        lens.append(len(t))
        by[r["kind"]].append(last_number(t) == r["answer"])
        det.append({**r, "output": t, "format": ok, "right": hit, "last_right": last_number(t) == r["answer"]})
    m = {"model": a.model, "shots": a.shots, "n": len(rows), "format": round(100 * form / len(rows), 1), "right": round(100 * right / len(rows), 1), "last_right": round(100 * loose / len(rows), 1), "mean_chars": round(sum(lens) / len(lens)),
         "last_right_by_kind": {k: round(100 * sum(v) / len(v), 1) for k, v in by.items()}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "score.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / "details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
