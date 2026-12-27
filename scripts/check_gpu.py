"""PyTorch가 GPU를 제대로 쓰는지 확인한다 (02-2). 사용 예: uv run python scripts/check_gpu.py"""
import time

import torch

print("PyTorch", torch.__version__, "/ 포함된 CUDA", torch.version.cuda)
print("GPU 사용 가능:", torch.cuda.is_available(), "/ GPU 수:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    info = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    x = torch.randn(4096, 4096, device=f"cuda:{i}", dtype=torch.bfloat16)
    start = time.time()
    y = x @ x
    torch.cuda.synchronize(i)
    print(f"{i}번 {info.name}: 전체 {total / 2**30:.1f}GB, 비어 있음 {free / 2**30:.1f}GB, "
          f"bf16 {'지원' if torch.cuda.is_bf16_supported() else '미지원'}, 행렬 곱 {'정상' if y.isfinite().all() else '오류'} ({time.time() - start:.2f}초)")
