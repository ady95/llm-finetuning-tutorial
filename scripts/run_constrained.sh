#!/usr/bin/env bash
# 학습한 모델에 제약 디코딩을 켜고 끈 비교. 인자: GPU번호, 이어서 "결과이름:어댑터폴더" 목록
# 예: bash scripts/run_constrained.sh 0 "epochs3-n50:outputs/size/epochs3-n50/adapter"
export CUDA_VISIBLE_DEVICES=$1; tmp=outputs/constrained-gpu$1/merged; shift
for job in "$@"; do
  IFS=: read -r name adapter <<< "$job"
  res=results/constrained/$name; mkdir -p "$res" "$tmp"
  .venv/bin/python training/merge_adapter.py "$adapter" "$tmp" > "$res.log" 2>&1 < /dev/null \
    && .venv/bin/python evaluation/eval_support.py --model "$tmp" --conditions minimal,minimal_schema,minimal_loose --out "$res" >> "$res.log" 2>&1 < /dev/null \
    || { echo "FAIL $name"; tail -c 600 "$res.log"; continue; }
  grep RESULT "$res.log" | sed "s/^/$name /"
done
rm -rf "$tmp"
