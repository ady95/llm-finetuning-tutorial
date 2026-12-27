"""LoRA 설정 비교를 집계한다 (04-5, 04-6). 사용 예: python scripts/summarize_lora.py lora-hparams lr2e-5 lr5e-5 lr1e-3 a8 r4 r64"""
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def load(d):
    m = json.loads(next(d.glob("*minimal.json")).read_text(encoding="utf-8"))
    i = json.loads((d / "train_info.json").read_text(encoding="utf-8"))
    ev = [x["eval_loss"] for x in i["log"] if "eval_loss" in x]
    tr = [x["loss"] for x in i["log"] if "loss" in x]
    return 100 * m["exact"], 100 * m["schema"], i["train_seconds"], i["peak_vram_gb"], ev, tr


if __name__ == "__main__":
    group, names = sys.argv[1], sys.argv[2:]
    for name in ["기준"] + names:
        ds = [ROOT / "results" / (f"data-size/epochs3-n500{s}" if name == "기준" else f"{group}/{name}-n500{s}") for s in ("", "-s1", "-s2")]
        R = [load(d) for d in ds if d.exists()]
        print(f"{name:8} 정답 {mean(r[0] for r in R):.1f} {[round(r[0], 1) for r in R]}  형식 {mean(r[1] for r in R):.1f}  {mean(r[2] for r in R):.0f}초  {max(r[3] for r in R):.1f}GB"
              f"  확인용 손실 {[[round(x, 4) for x in r[4]] for r in R]}  학습 손실 첫/끝 {[(round(r[5][0], 2), round(r[5][-1], 4), round(max(r[5][3:]), 3)) for r in R]}")
