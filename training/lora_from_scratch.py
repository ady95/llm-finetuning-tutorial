"""LoRA 층을 직접 만들어 원리를 확인한다 (04-2). GPU가 없어도 몇 초 안에 끝난다.

사용 예: python training/lora_from_scratch.py
"""
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base = base.requires_grad_(False)                  # 원래 층은 얼린다
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / rank)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))   # 0에서 시작한다
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merge(self):
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        merged.load_state_dict(self.base.state_dict())
        merged.weight.data += (self.B @ self.A) * self.scale
        return merged


def main():
    torch.manual_seed(0)
    base = nn.Linear(1024, 1024, bias=False)
    layer = LoRALinear(base)
    x = torch.randn(512, 1024)

    trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    print(f"원래 층 {base.weight.numel():,}개, 학습할 값 {trainable:,}개 ({trainable / base.weight.numel():.1%})")
    print("학습 전 출력이 같은가:", torch.equal(layer(x), base(x)))

    # 원래 층과 조금 다른 목표를 배우게 한다. 차이는 rank 4짜리 변화다
    change = torch.randn(1024, 4) @ torch.randn(4, 1024) / 100
    target = base(x).detach() + x @ change.T
    before = base.weight.clone()
    opt = torch.optim.AdamW([layer.A, layer.B], lr=1e-3, weight_decay=0)
    for step in range(301):
        loss = nn.functional.mse_loss(layer(x), target)
        if step % 100 == 0:
            print(f"{step:3d}단계 손실 {loss.item():.6f}")
        opt.zero_grad()
        loss.backward()
        opt.step()

    print("원래 가중치가 그대로인가:", torch.equal(before, base.weight))
    merged = layer.merge()
    print("병합 뒤 출력 차이의 최댓값:", f"{(merged(x) - layer(x)).abs().max().item():.1e}")


if __name__ == "__main__":
    main()
