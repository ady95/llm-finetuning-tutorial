#!/usr/bin/env bash
# 학습 데이터 양 비교. 인자: GPU번호, 이어서 "이름:건수:추가 인자" 목록
# 예: bash scripts/run_data_size.sh 0 "steps375-n50:50:--max-steps 375"
# 다른 비교 실험은 GROUP으로 폴더를 나눈다. 예: GROUP=loss-mask bash scripts/run_data_size.sh 0 "full-n100:100:--warmup 2 --loss full"
if [ -n "$GROUP" ]; then O=outputs/$GROUP R=results/$GROUP; else O=outputs/size R=results/data-size; fi
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; shift
for job in "$@"; do
  IFS=: read -r name n extra <<< "$job"
  out=$O/$name; res=$R/$name; mkdir -p "$out" "$res"
  .venv/bin/python training/train_lora.py --data datasets/support/train_v1/sft.jsonl --out "$out" --n-train "$n" $extra \
    > "$out/train.log" 2>&1 < /dev/null || { echo "FAIL train $name"; tail -c 600 "$out/train.log"; continue; }
  .venv/bin/python evaluation/eval_support.py --model "$out/merged" --conditions minimal --out "$res" $EVAL_ARGS \
    > "$out/eval.log" 2>&1 < /dev/null || { echo "FAIL eval $name"; tail -c 600 "$out/eval.log"; continue; }
  cp "$out/train_info.json" "$res/"
  rm -rf "$out/merged"   # 8.5GB. 어댑터에서 다시 만들 수 있다
  echo "$name $(grep RESULT "$out/eval.log")"
done
