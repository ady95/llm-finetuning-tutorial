"""학습 데이터 양 비교 결과를 표본별로 모아 표로 출력한다. 사용 예: python scripts/summarize_data_size.py"""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results"


def load(mode, n, s):
    name = "epochs3" if n == 1000 else mode  # 1,000건은 3에폭이 곧 375스텝이다
    d = ROOT / "lora-r16-n1000" if (n, s) == (1000, 0) else ROOT / "data-size" / (f"{name}-n{n}" + (f"-s{s}" if s else ""))
    m = json.loads((d / "merged_minimal.json").read_text(encoding="utf-8"))
    return m, json.loads((d / "train_info.json").read_text(encoding="utf-8")), d


if __name__ == "__main__":
    for mode in ("epochs3", "steps375"):
        for n in (50, 100, 500, 1000):
            r = [load(mode, n, s) for s in (0, 1, 2)]
            ex = [100 * m["exact"] for m, _, _ in r]
            print(f"{mode:9}{n:5}건 스텝 {r[0][1]['steps']:3}  정답률 {' / '.join(f'{x:.1f}' for x in ex)}  평균 {mean(ex):.1f}"
                  f"  최대-최소 {max(ex) - min(ex):.1f}  스키마 {mean(100 * m['schema'] for m, _, _ in r):.1f}"
                  f"  학습 {mean(i['train_seconds'] for _, i, _ in r):.0f}초  VRAM {max(i['peak_vram_gb'] for _, i, _ in r)}GB")
