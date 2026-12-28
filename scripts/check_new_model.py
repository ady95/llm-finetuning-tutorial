"""모델을 바꾸기 전에 확인할 것을 가중치를 내려받지 않고 점검한다 (부록 F).

설정과 토크나이저만 내려받고, 모델은 값이 없는 껍데기(meta)로 만들어 층 이름과 파라미터 수를 센다.
사용 예: uv run python scripts/check_new_model.py google/gemma-4-E4B-it
"""
import argparse
import re
import sys
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from train_multi import TARGETS  # noqa: E402

CHAT = [{"role": "system", "content": "JSON으로만 답하세요."}, {"role": "user", "content": "주문 취소해 주세요."}, {"role": "assistant", "content": "ANSWER"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    name = ap.parse_args().model
    card = HfApi().model_info(name).card_data
    print("라이선스 표기:", card.license if card else "없음")

    tok = AutoTokenizer.from_pretrained(name)
    print("시작 토큰:", tok.bos_token, "| 종료 토큰:", tok.eos_token, "| 저절로 붙는 시작 토큰:", tok("a")["input_ids"][0] == tok.bos_token_id)
    full = tok.apply_chat_template(CHAT, tokenize=False, enable_thinking=False)
    prompt = tok.apply_chat_template(CHAT[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    after = full.split("ANSWER")[-1].strip()
    print("답 바로 앞:", repr(prompt[-45:]))
    print("답 바로 뒤:", repr(after), "| 종료 토큰과 같은가:", after == tok.eos_token)
    # 학습할 때의 프롬프트가 대화 전체의 앞부분과 같아야 추론할 때와 어긋나지 않는다
    print("프롬프트가 대화 전체의 앞부분과 같은가:", full.startswith(prompt))

    config = AutoConfig.from_pretrained(name)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    total = sum(p.numel() for p in model.parameters())
    linear = {n: m.weight.numel() for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    # 4bit로 줄어드는 것은 선형 층뿐이다. 임베딩과 출력층은 16bit로 남는다
    small = sum(v for n, v in linear.items() if n != "lm_head")
    hit = {n for n in linear if re.fullmatch(TARGETS, n)}
    text = {n for n in linear if "language_model" in n}
    print(f"파라미터: {total / 1e9:.2f}B | 16bit 가중치: {total * 2 / 2**30:.1f}GB | 4bit 가중치: 약 {(small / 2 + (total - small) * 2) / 2**30:.1f}GB")
    print(f"LoRA를 붙일 층: {len(hit)}개 | 끝 이름: {sorted({n.split('.')[-1] for n in hit})}")
    print("붙지 않는 언어 모델 층:", sorted({re.sub(r"[.]\d+[.]", ".N.", n) for n in text - hit}) or "없음")


if __name__ == "__main__":
    main()
