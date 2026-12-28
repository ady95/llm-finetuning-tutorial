"""답을 만들 때 쌓이는 캐시의 크기를 계산값과 비교한다 (부록 A). CPU에서도 실행된다.

사용 예: uv run python scripts/measure_cache.py --model Qwen/Qwen3.5-0.8B --lengths 256,1024
"""
import argparse

import torch
from transformers import AutoModelForImageTextToText


def tensors(x, seen):
    """캐시 안의 텐서를 빠짐없이 한 번씩 찾는다."""
    if torch.is_tensor(x):
        if id(x) not in seen:
            seen.add(id(x))
            yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from tensors(v, seen)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from tensors(v, seen)
    elif hasattr(x, "__dict__") and id(x) not in seen:
        seen.add(id(x))
        yield from tensors(vars(x), seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lengths", default="256,1024")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    c = model.config.get_text_config()
    kinds = getattr(c, "layer_types", None) or ["full_attention"] * c.num_hidden_layers
    full = sum(k == "full_attention" for k in kinds)
    heads, dim = c.num_key_value_heads, getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    per = 2 * full * heads * dim * 2  # 키와 값 두 벌 x 층 x 헤드 x 차원 x 2바이트
    print(f"{a.model}: 전체 {len(kinds)}층 가운데 일반 어텐션 {full}층, KV 헤드 {heads}개, 차원 {dim} -> 계산값 토큰당 {per / 1024:.1f}KB")
    for n in map(int, a.lengths.split(",")):
        ids = torch.randint(1000, 20000, (1, n), device=a.device)
        with torch.no_grad():
            cache = model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        size = [t.numel() * t.element_size() for t in tensors(cache, set())]
        grow = sum(t.numel() * t.element_size() for t in tensors(cache, set()) if n in t.shape)
        print(f"{n}토큰: 실제 {sum(size) / 2**20:.2f}MB = 토큰 수만큼 느는 부분 {grow / 2**20:.2f}MB + 고정 {(sum(size) - grow) / 2**20:.2f}MB | 계산값 {n * per / 2**20:.2f}MB")


if __name__ == "__main__":
    main()
