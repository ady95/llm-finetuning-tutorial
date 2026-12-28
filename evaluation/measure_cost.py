"""모델마다 문의를 얼마나 빨리, 전기를 얼마나 쓰며 처리하는지 잰다 (10-2). 정답률은 따로 재고 여기서는 속도만 본다.

사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/measure_cost.py --model outputs/first-lora/merged --condition minimal --gpu-ids 0 --out results/cost/4b-lora.json
"""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from eval_support import ROOT, SPEC, fewshots, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", choices=["minimal", "spec", "fewshot"], required=True)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--gpu-ids", default="0", help="nvidia-smi에서 전력을 읽을 GPU 번호")
    ap.add_argument("--quantization")
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--memory", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = load(ROOT / "datasets/support/train_v1/sft.jsonl")[: a.limit]
    system = rows[0]["messages"][0]["content"] + ("" if a.condition == "minimal" else SPEC)
    shots = fewshots(ROOT / "datasets/support/pilot/sft.jsonl") if a.condition == "fewshot" else []
    chats = [[{"role": "system", "content": system}, *shots, r["messages"][1]] for r in rows]
    llm = LLM(a.model, tensor_parallel_size=len(a.gpu_ids.split(",")), max_model_len=a.max_model_len, gpu_memory_utilization=a.memory, seed=0, max_num_seqs=a.max_num_seqs, quantization=a.quantization,
              limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(temperature=0 if not a.thinking else 1.0, top_p=1 if not a.thinking else 0.95, max_tokens=200 if not a.thinking else a.max_model_len - 1200)
    kw = {"chat_template_kwargs": {"enable_thinking": a.thinking}, "use_tqdm": False}
    llm.chat(chats[:16], sp, **kw)  # 준비 운동
    watts, stop = [], threading.Event()

    def watch():
        while not stop.wait(0.5):
            out = subprocess.run(["nvidia-smi", "-i", a.gpu_ids, "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            watts.append(sum(float(x) for x in out.split()))
    th = threading.Thread(target=watch)
    th.start()
    t = time.time()
    outs = llm.chat(chats, sp, **kw)
    seconds = time.time() - t
    stop.set()
    th.join()
    n, power = len(rows), sum(watts) / max(1, len(watts))
    m = {"model": a.model, "condition": a.condition, "thinking": a.thinking, "gpus": len(a.gpu_ids.split(",")), "requests": n, "seconds": round(seconds, 1), "requests_per_second": round(n / seconds, 2),
         "input_tokens": round(sum(len(o.prompt_token_ids) for o in outs) / n, 1), "output_tokens": round(sum(len(o.outputs[0].token_ids) for o in outs) / n, 1),
         "watts": round(power), "wh_per_1000": round(power * seconds / 3600 / n * 1000, 2), "gpu_seconds_per_1000": round(seconds * len(a.gpu_ids.split(",")) / n * 1000, 1)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
