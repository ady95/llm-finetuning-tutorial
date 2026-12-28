"""영수증 이미지에서 정보를 뽑는 모델을 평가한다 (부록 E).

조건: minimal(학습 때와 같은 짧은 지시), spec(형식과 규칙을 설명), constrained(spec + JSON Schema 제약 디코딩)
사용 예: CUDA_VISIBLE_DEVICES=0 uv run python evaluation/eval_receipt.py --conditions spec,constrained --out results/receipt/base-4B
"""
import argparse
import base64
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_receipt_data import SPEC, SYSTEM  # noqa: E402

DATA = ROOT / "datasets/receipt"
KEYS = ["store", "date", "total", "discount", "payment", "kinds"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": KEYS, "properties": {
    "store": {"type": "string", "maxLength": 30}, "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}, "total": {"type": "integer"},
    "discount": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "payment": {"enum": ["CARD", "CASH", "TRANSFER"]}, "kinds": {"type": "integer"}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--conditions", default="minimal")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    rows = [json.loads(l) for l in open(DATA / "test.jsonl", encoding="utf-8")]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=32, limit_mm_per_prompt={"image": 1, "video": 0})
    a.out.mkdir(parents=True, exist_ok=True)
    for c in a.conditions.split(","):
        chats = []
        for r in rows:
            url = "data:image/png;base64," + base64.b64encode((DATA / r["image"]).read_bytes()).decode()
            chats.append([{"role": "system", "content": SYSTEM + ("" if c == "minimal" else SPEC)}, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])
        sp = SamplingParams(temperature=0, max_tokens=200, structured_outputs=StructuredOutputsParams(json=SCHEMA) if c == "constrained" else None)
        tot, det = Counter(), []
        for r, o in zip(rows, llm.chat(chats, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)):
            text, gold = o.outputs[0].text.strip(), r["label"]
            try:
                got = json.loads(text)
            except ValueError:
                got = None
            form = isinstance(got, dict) and set(got) == set(KEYS)
            wrong = [k for k in KEYS if not form or type(got[k]) is not type(gold[k]) or got[k] != gold[k]]
            tot.update(["format"] * form + ["exact"] * (not wrong) + [k for k in KEYS if k not in wrong])
            det.append({"id": r["id"], "label": gold, "output": text, "wrong": wrong})
        m = {"model": a.model, "condition": c, "n": len(rows), **{k: round(100 * tot[k] / len(rows), 1) for k in ["format", "exact", *KEYS]}}
        (a.out / f"{c}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.out / f"{c}.details.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in det), encoding="utf-8")
        print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
