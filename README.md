# llm-finetuning-tutorial

<a href="https://wikidocs.net/book/22776"><img src="assets/book-cover.png" alt="LLM 파인튜닝 따라하기 책표지" width="280"></a>

위키독스 책 [《LLM 파인튜닝 따라하기》](https://wikidocs.net/book/22776)의 예제코드입니다. 가상 쇼핑몰의 고객 문의를 여섯 필드의 JSON으로 바꾸는 과제로 데이터 생성, 학습, 평가를 실행합니다.

**책 구매**

- YES24: 준비중
- 교보문고: 준비중
- 위키독스: [https://wikidocs.net/book/22776](https://wikidocs.net/book/22776)

## 환경

Ubuntu 22.04, RTX 3090 24GB × 2, Python 3.12에서 실행했습니다. 학습과 평가는 GPU 한 장으로도 됩니다.

```bash
uv sync --frozen
```

주요 버전: PyTorch 2.14.0, Transformers 5.27.1, TRL 1.20.0, PEFT 0.22.0, vLLM 0.36.0 (전체는 `uv.lock`)

## 구성

| 경로 | 내용 | 책 |
|---|---|---|
| `scripts/measure_arithmetic.py` | 자릿수별 계산 정확도 측정 | 01-4 |
| `scripts/check_gpu.py` | GPU 확인 | 02-2 |
| `scripts/measure_memory.py` | 학습 메모리와 속도 측정 | 02-1 |
| `scripts/measure_cache.py` | KV 캐시의 계산값과 실제 크기 비교 (CPU에서도 실행) | 부록 A |
| `training/train_unsloth.py` | Unsloth로 같은 학습 실행 (별도 환경 필요) | 02-4 |
| `training/train_multi.py` | GPU 두 장 사용 방법 비교 (DDP, FSDP, 층 나누기) | 02-5 |
| `scripts/compare_tokenizers.py` | 모델별 토크나이저 비교 | 03-2 |
| `scripts/compare_responses.py` | Base와 Instruct 모델의 응답 비교 | 03-3 |
| `scripts/generate_support_data.py` | 합성 데이터 생성과 자동 검증 | 03-5, 03-6 |
| `training/train_lora.py` | LoRA SFT. `--full`은 전체 학습, `--qlora`는 4bit 학습 | 04-1 ~ 04-6 |
| `training/lora_from_scratch.py` | LoRA 층 직접 만들기 (GPU 없이 실행) | 04-2 |
| `scripts/generate_style_data.py`, `evaluation/eval_style.py` | 말투 바꾸기 데이터 생성과 평가 | 04-2 |
| `evaluation/judge_style.py` | 뜻이 유지됐는지 다른 모델로 판정 | 04-2 |
| `datasets/style` | 말투 바꾸기 학습 329건, 시험 60건, 다른 분야 시험 12건 | 04-2 |
| `scripts/shop_db.py` | 가상 쇼핑몰 DB와 SQL 채점 함수 | 05-4 |
| `scripts/generate_sql_data.py`, `evaluation/eval_sql.py`, `scripts/summarize_sql.py` | 자연어-SQL 데이터 생성, 평가, 집계 | 05-4 |
| `datasets/sql` | 자연어-SQL 학습 654건, 시험 150건 | 05-4 |
| `scripts/tool_defs.py` | 가상 도구 정의와 도구 호출 채점 함수 | 05-5 |
| `scripts/generate_tool_data.py`, `evaluation/eval_tools.py`, `scripts/summarize_tools.py` | 도구 호출 데이터 생성, 평가, 집계 | 05-5 |
| `datasets/tools` | 도구 호출 학습 394건, 시험 200건, 학습에 없던 도구 시험 60건 | 05-5 |
| `scripts/generate_policy_data.py`, `scripts/build_policy_sets.py`, `scripts/build_policy_extra.py` | 가상 가게 규정과 학습 파일, 시험 문제 생성 | 06-1 ~ 06-4 |
| `datasets/policy` | 가상 규정 200개, 문서 400건, 규정이 바뀐 뒤의 문서와 시험 | 06-1 ~ 06-4 |
| `training/train_cpt.py` | 원문만 읽히는 추가 사전학습. `--full`은 전체 학습 | 06-2, 06-3 |
| `evaluation/eval_policy.py` | 외운 규정을 여섯 가지 방식으로 시험 | 06-1 ~ 06-3 |
| `evaluation/eval_rag.py` | 프롬프트, RAG, 파인튜닝 비교 | 06-4 |
| `evaluation/eval_general.py` | 파인튜닝 뒤에도 원래 능력이 남아 있는지 시험. KMMLU 문제는 실행할 때 내려받습니다 | 06-5 |
| `scripts/build_general_replay.py` | 업무 데이터에 섞을 일반 대화 생성 | 06-5 |
| `scripts/collect_preferences.py`, `scripts/check_pairs.py` | 모델의 실제 오류로 선호 데이터를 만들고 점검 | 07-2 |
| `training/train_pref.py` | DPO, ORPO, KTO 학습. `--sft-weight`로 SFT 손실을 함께 쓴다 | 07-3, 07-4 |
| `scripts/collect_policy_preferences.py` | 문서 읽기 모델과 규정을 외운 모델의 틀린 답 모으기 | 07-3, 07-5 |
| `scripts/collect_feedback.py` | 좋아요, 싫어요만 있는 데이터 흉내 내기 | 07-4 |
| `scripts/build_balanced_pairs.py` | 모른다고 답할 질문과 아는 질문을 반반 섞기 | 07-5 |
| `evaluation/eval_agreement.py` | 여러 번 물어 답이 흔들리는 문의 찾기 | 07-5 |
| `training/rewards.py`, `tests/test_rewards.py` | 보상함수와 학습 전 시험 (GPU 없이 실행) | 08-3 |
| `training/train_grpo.py` | 형식·규칙·정답 보상으로 GRPO 학습 | 08-4, 08-5 |
| `scripts/build_self_training.py` | 규칙을 통과한 답을 골라 자기 학습 데이터 만들기 | 08-4 |
| `scripts/label_with_teacher.py`, `datasets/support/distill` | 27B 교사의 답으로 학습 데이터 만들기 | 09-1 |
| `scripts/generate_expense_data.py`, `evaluation/eval_expense.py` | 가상 회사의 경비 전표 데이터 생성과 평가 | 09-2 |
| `scripts/generate_report_data.py`, `evaluation/eval_report.py` | 경비 보고서 데이터 생성, 형식과 숫자를 나눈 채점 | 09-2 |
| `scripts/generate_ontology_data.py`, `scripts/ontology.py`, `datasets/ontology` | 업무 설명과 온톨로지 데이터, 형식·의미 검증 | 09-3 |
| `evaluation/eval_ontology.py` | 온톨로지 추출 평가와 검증 결과를 알려 주고 다시 묻기 | 09-3 |
| `scripts/agent_env.py` | 가상 쇼핑몰 도구와 회사 규정, 승인 없는 환불을 막는 코드 (GPU 없이 실행) | 09-4 |
| `scripts/generate_agent_data.py`, `datasets/agent` | 여러 단계를 거치는 도구 호출 데이터 생성 | 09-4 |
| `evaluation/eval_agent.py`, `results/agent` | 에이전트를 끝까지 실행해 성공률과 승인 없는 환불 세기 | 09-4 |
| `training/train_27b.py`, `results/27b` | 27B를 GPU 두 장에 나눠 싣고 QLoRA로 학습 | 09-5 |
| `scripts/generate_receipt_data.py`, `datasets/receipt` | 가상 영수증 이미지와 정답 만들기. 이미지는 143MB라서 표본 두 장만 넣었고 직접 만들어야 한다. `pillow`와 한글 글꼴(Noto CJK, 은글꼴, 백묵)이 필요하다 | 부록 E |
| `training/train_vision.py`, `evaluation/eval_receipt.py`, `results/receipt` | 이미지와 글을 함께 학습하고 항목별로 채점 | 부록 E |
| `scripts/run_data_size.sh` | 학습 데이터 양 비교 | 04-4 |
| `evaluation/eval_support.py` | vLLM 평가 | 04-4, 05-6 |
| `scripts/check_new_model.py` | 새 모델의 종료 토큰, 크기, LoRA가 붙는 층을 가중치 없이 점검 | 부록 F |
| `evaluation/compare_runs.py` | 두 평가 결과를 비교해 새 모델의 합격 여부 판정 (GPU 없이 실행) | 10-1 |
| `evaluation/eval_server.py`, `results/deploy` | OpenAI 호환 서버(vLLM, llama.cpp)의 정답률, 처리량, 지연 시간 측정 | 10-3, 10-4 |
| `evaluation/measure_cost.py`, `results/cost` | 모델마다 처리량, GPU 시간, 전력량 측정 | 10-2 |
| `scripts/mask_pii.py` | 문의에서 연락처와 번호 지우기 (GPU 없이 실행) | 10-5 |
| `evaluation/watch_drift.py` | 두 기간의 답을 비교해 문의의 변화 알리기 (GPU 없이 실행) | 10-5 |
| `scripts/desk_env.py`, `datasets/desk` | 사내 신청 도우미의 규정, 날짜 계산, 가상 신청 글. 직접 실행하면 규정 코드를 시험한다 (GPU 없이 실행) | 11장 |
| `scripts/generate_desk_data.py`, `scripts/label_desk.py` | 신청 글 만들기(`test2`는 첫 시험에서 떨어진 뒤 만든 새 시험지), 27B 교사로 답을 달고 사람이 볼 것 고르기 | 11-1, 11-2, 11-3, 11-5 |
| `evaluation/eval_desk.py`, `results/desk` | 읽기만 맡길 때와 판단까지 맡길 때의 처리 성공률 측정 | 11-2, 11-3 |
| `scripts/desk_app.py`, `evaluation/eval_desk_app.py` | 승인과 기록이 있는 도우미 서버, 서버의 정답률과 지연 시간 측정. 학습하지 않은 27B로 읽을 때는 `--reader base --shots 6 --read-policy` | 11-4, 11-5 |
| `tests/test_desk_app.py` | 모델 없이 승인과 기록 시험하기 (GPU 없이 실행) | 11-5 |
| `evaluation/eval_adapter.py` | 어댑터를 합치지 않고 평가 | 04-3 |
| `evaluation/eval_template.py` | 학습 때와 다른 프롬프트 형식으로 평가 | 03-4 |
| `evaluation/eval_math.py` | 계산 문제의 형식과 정답을 유형별로 채점 | 08-5 |
| `training/merge_adapter.py` | 저장한 어댑터를 기본 모델에 합치기 | 05-6 |
| `training/train_grpo_math.py` | 형식만 채점할 때와 정답까지 채점할 때를 비교하는 GRPO | 08-5 |
| `scripts/summarize_lora.py` | 학습률, Rank, Alpha, LoRA 변형 비교 집계 | 04-5, 04-6 |
| `scripts/summarize_data_quality.py` | 쏠린 학습 데이터와 평가 데이터 비교 집계 | 03-5 |
| `scripts/summarize_json_style.py` | 정답 JSON의 표기 방식 비교 집계 | 05-2 |
| `scripts/segment_loss.py`, `scripts/stop_probability.py` | 구간별 손실과 종료 토큰 확률 측정 | 05-3 |
| `scripts/run_constrained.sh`, `scripts/summarize_constrained.py` | 제약 디코딩 비교와 집계 | 05-6 |
| `scripts/generate_math_data.py` | 단계별 계산 문제와 정답을 코드로 생성 | 08-5 |
| `datasets/support/train_v1` | 학습 데이터 1,029건 | |
| `datasets/support/pilot_v2` | **평가 데이터 193건. 학습에 쓰지 않습니다** | |
| `datasets/support/pilot` | 1차 시범 데이터 194건. Few-shot 예시용 | |
| `results/` | 실측 결과 | |

## 실행

```bash
# 1. 기본 모델 평가
CUDA_VISIBLE_DEVICES=0 uv run python evaluation/eval_support.py

# 2. LoRA 학습 (1,000건, 약 5분, 최대 VRAM 약 15GB)
CUDA_VISIBLE_DEVICES=0 uv run python training/train_lora.py \
  --data datasets/support/train_v1/sft.jsonl --out outputs/lora-r16-n1000

# 3. 학습한 모델 평가
CUDA_VISIBLE_DEVICES=0 uv run python evaluation/eval_support.py \
  --model outputs/lora-r16-n1000/merged --conditions minimal --out results/my-run

# 4. 데이터 양 비교 (3에폭의 워밍업은 50·100·500·1,000건에 각각 1·2·10·20스텝)
bash scripts/run_data_size.sh 0 "epochs3-n100:100:--warmup 2" "steps375-n100:100:--max-steps 375"

# 손실 범위와 종료 토큰 비교 (05-3)
GROUP=loss-mask bash scripts/run_data_size.sh 0 "full-n500:500:--warmup 10 --loss full" "noeos-n500:500:--warmup 10 --no-eos"

# JSON 표기 방식 비교 (05-2). null을 생략한 모델은 EVAL_ARGS="--fill-null"로 평가
GROUP=json-style bash scripts/run_data_size.sh 0 "action-first-n100:100:--warmup 2 --style action-first"

# 처리 유형 세 가지를 5건씩만 남기고 학습 (03-5). --rare-keep 0이면 모두 뺀다
GROUP=data-quality bash scripts/run_data_size.sh 0 "skew-n500:500:--warmup 10 --rare CANCEL_ORDER,ACCEPT_EXCHANGE,CHECK_REFUND"

# 학습률과 Rank 비교 (04-5)
GROUP=lora-hparams bash scripts/run_data_size.sh 0 "lr5e-5-n500:500:--warmup 10 --lr 5e-5" "r4-n500:500:--warmup 10 --rank 4 --alpha 8"

# LoRA 변형 비교 (04-6). DoRA는 24GB에서 배치 2가 필요하다
GROUP=lora-variants bash scripts/run_data_size.sh 0 "dora-n500:500:--warmup 10 --variant dora --batch 2 --accum 4" "pissa-lr5e-5-n500:500:--warmup 10 --variant pissa --lr 5e-5"

# QLoRA (04-3). 9B는 평가할 때 EVAL_ARGS="--max-num-seqs 64"가 필요하다
GROUP=qlora bash scripts/run_data_size.sh 0 "qlora-n500:500:--warmup 10 --qlora"

# 모델 전체 학습 (04-1). 0.8B도 최대 VRAM 약 16GB가 필요하다
GROUP=full-ft bash scripts/run_data_size.sh 0 "full5e-6-n500:500:--model Qwen/Qwen3.5-0.8B --warmup 10 --full --lr 5e-6"

# 암기 확인 (04-1). 학습에 쓴 50건만 채점한다
CUDA_VISIBLE_DEVICES=0 uv run python training/train_lora.py --model Qwen/Qwen3.5-0.8B --data datasets/support/train_v1/sft.jsonl \
  --out outputs/memo --n-train 50 --warmup 2 --full --lr 2e-5 --epochs 20
CUDA_VISIBLE_DEVICES=0 uv run python evaluation/eval_support.py --model outputs/memo/merged --conditions minimal \
  --data datasets/support/train_v1/scenarios.jsonl --only outputs/memo/train_info.json --out results/my-memo

# LoRA를 붙이는 층 비교 (04-2)
GROUP=lora-targets bash scripts/run_data_size.sh 0 "qv-n500:500:--warmup 10 --targets qv" "mlp-n500:500:--warmup 10 --targets mlp"

# 말투 바꾸기 (04-2)
CUDA_VISIBLE_DEVICES=0 uv run python training/train_lora.py --data datasets/style/sft.jsonl --style raw \
  --n-pool 300 --n-train 300 --warmup 5 --out outputs/style-n300
CUDA_VISIBLE_DEVICES=0 uv run python evaluation/eval_style.py --model outputs/style-n300/merged --conditions plain --out results/my-style

# 자연어를 SQL로 (05-4). 최대 VRAM 약 22GB
CUDA_VISIBLE_DEVICES=0 uv run python training/train_lora.py --data datasets/sql/sft.jsonl --style raw --max-length 2048 \
  --n-pool 600 --n-train 600 --warmup 10 --out outputs/sql-n600
CUDA_VISIBLE_DEVICES=0 uv run python evaluation/eval_sql.py --model outputs/sql-n600/merged --conditions schema --out results/my-sql

# 도구 호출 (05-5). 도구 정의가 길어 한 번에 1건씩 넣는다
CUDA_VISIBLE_DEVICES=0 uv run python training/train_lora.py --data datasets/tools/sft.jsonl --style raw --max-length 2048 \
  --batch 1 --accum 8 --n-pool 350 --n-train 350 --warmup 5 --out outputs/tools-n350
CUDA_VISIBLE_DEVICES=0 uv run python evaluation/eval_tools.py --model outputs/tools-n350/merged --conditions plain --out results/my-tools

# 5. 제약 디코딩 비교 (4번에서 만든 어댑터 사용)
bash scripts/run_constrained.sh 0 "epochs3-n100:outputs/size/epochs3-n100/adapter"
```

데이터를 새로 만들려면 `openai` 패키지를 추가로 설치하고 `OPENAI_API_KEY`, `OPENAI_MODEL` 환경 변수를 설정합니다. 교사 모델의 이용 약관을 먼저 확인하세요.

## 실측 결과 (2026-12-27)

Qwen3.5-4B, 평가 데이터 193건에서 여섯 필드를 모두 맞힌 비율입니다. 기본 모델은 한 번, 학습 모델은 표본과 시드를 바꿔 세 번 측정했습니다.

| 기본 모델 | 정답률 |
|---|---|
| 짧은 프롬프트 | 0% |
| 규칙 설명 | 53.4% |
| 규칙 설명 + 예시 5개 | 60.1% |
| 규칙 설명 + 예시 5개 + 제약 디코딩 | 59.1% |

| 학습 데이터 (짧은 프롬프트) | 3에폭: 평균 (세 번의 결과) | 375스텝: 평균 (세 번의 결과) |
|---|---|---|
| 50건 | 38.2% (47.7 / 29.5 / 37.3) | 64.4% (64.8 / 67.4 / 61.1) |
| 100건 | 67.8% (69.4 / 58.5 / 75.6) | 83.1% (82.9 / 83.4 / 82.9) |
| 500건 | 96.2% (97.4 / 95.9 / 95.3) | 95.9% (95.9 / 95.3 / 96.4) |
| 1,000건 | 94.5% (95.9 / 95.9 / 91.7) | 3에폭과 같음 |

첫 번째는 기본 표본, 나머지는 `--sample-seed 1`과 `2`입니다. `python scripts/summarize_data_size.py`로 다시 집계할 수 있습니다.

학습 데이터와 평가 데이터를 같은 생성기로 만들었고, 평가 데이터를 사람이 모두 검수하지는 않았습니다. 다른 업무에서도 같은 건수로 충분하다는 뜻은 아닙니다.

## 데이터

모두 가상 쇼핑몰과 가상 회사를 가정한 합성 데이터이며 실제 고객 정보는 없습니다. 정답은 코드의 업무 규칙이 정하고, 문의 문장은 OpenAI 모델로 생성했습니다.

## 라이선스

- **코드**는 [MIT 라이선스](LICENSE)입니다. 책표지 이미지(`assets/book-cover.png`)는 여기에 들어가지 않습니다.
- **`datasets`의 글**은 대부분 OpenAI 모델이 썼습니다. 다른 모델의 학습이나 서비스에 쓰기 전에 [OpenAI 이용 약관](https://openai.com/policies/)을 직접 확인하세요.
- **`results`의 답**은 실험에 쓴 공개 모델들이 만든 것입니다. 사실과 다른 내용이 섞여 있습니다.
- **모델과 외부 데이터**는 들어 있지 않습니다. 실행할 때 내려받으며 각각의 라이선스를 따릅니다. KMMLU는 문제를 담지 않고 모델이 고른 답과 정답 기호만 남겼습니다.
