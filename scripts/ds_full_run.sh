#!/usr/bin/env bash

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

# 1. 预处理数据并生成四个相位阈值的 ECMAD 缓存
python scripts/ds003478_ecmad.py prepare \
  --data-dir /home/sujunhang/Data/ds003478-1.1.0 \
  --output-dir cache/ecmad_cache \
  --workers 16 || exit 1

# 2. 为 XGBoost 提取 13 组特征
python scripts/prepare_ds003478_nested_features.py \
  --cache cache/ecmad_cache \
  --workers 16 || exit 1

# 3. 依次运行 EEGNet 和 XGBoost 的全部 106 个外层折
for method in eegnet xgboost; do
  for outer_index in {0..105}; do
    echo "Running ${method}, outer fold ${outer_index}/105"
    python scripts/run_ds003478_nested_cv.py \
      --cache cache/ecmad_cache \
      --output results/ds003478-1.1.0-nested \
      --method "$method" \
      --outer-index "$outer_index" \
      --workers 16 || {
        echo "Failed at ${method}, outer fold ${outer_index}"
        exit 1
      }
  done
done

# 4. 全部 26 × 106 个条件完成后汇总
python scripts/summarize_ds003478_nested_cv.py \
  --cache cache/ecmad_cache \
  --output results/ds003478-1.1.0-nested