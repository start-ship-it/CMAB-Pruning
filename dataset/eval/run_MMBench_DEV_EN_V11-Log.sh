#!/bin/bash
# Reference sample counts: TextVQA_VAL (100) | ChartQA_TEST (100) | MME (2374) | POPE (600) | OCRBench (1000)
# Related VLMEvalKit files:
# - VLMEvalKit/vlmeval/config.py (line 1170)
# - VLMEvalKit/vlmeval/dataset/image_base.py (line 45)
# - VLMEvalKit/vlmeval/vlm/qwen3_vl/model.py

# ===== Environment Configuration =====
export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=https://hf-mirror.com
export WORK_DIR="./outputs_vlmeval_qwen2.5_vl_7b"
export VLMEVAL_DIR="./VLMEvalKit"

# ===== Navigate to VLMEvalKit Directory =====
cd "${VLMEVAL_DIR}" || { echo "❌ Error: VLMEvalKit directory not found at ${VLMEVAL_DIR}!"; exit 1; }

echo "🚀 Starting fast validation (Mini-Benchmark, 50% sparsity) - evaluating the first 100 samples..."

# ===== OCRBench Evaluation =====
python run.py \
    --data OCRBench \
    --model Qwen2.5-VL-7B-Instruct \
    --mode all \
    --judge exact_matching \
    --work-dir "${WORK_DIR}" \
    --verbose \
    --retry 3 \
    --ignore

# chmod +x run_MMBench_DEV_EN_V11-Log.sh
# ./run_MMBench_DEV_EN_V11-Log.sh
# rm -rf .Trash-0
