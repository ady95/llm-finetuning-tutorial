"""저장해 둔 LoRA 어댑터를 기본 모델에 합쳐 저장한다. 사용 예: python training/merge_adapter.py <어댑터 폴더> <출력 폴더> [합칠 모델]"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL = "Qwen/Qwen3.5-4B"

if __name__ == "__main__":
    adapter, out = sys.argv[1:3]
    base = sys.argv[3] if len(sys.argv) > 3 else MODEL  # CPT 모델 위에 학습한 어댑터라면 그 CPT 모델을 적는다
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map={"": 0})
    PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(MODEL).save_pretrained(out)
