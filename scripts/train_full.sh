#!/usr/bin/env bash
# ============================================================================
# 全量训练 + 自动预测 + 自动评测脚本（自动根据当前机器 GPU 数量维持总 Batch Size = 16）
#
# 论文超参数对齐 (Section 4.4):
#   lora_rank=16, expert_num=8 (每个专家秩=2), lr=2e-4, total_batch_size=16, max_len=2048
#   训练集共 46,776 条样本 -> total_batch_size=16 时 1 epoch ≈ 2,924 步, 4 epochs ≈ 12,000 步
#
# 用法:
#   bash scripts/train_full.sh qwen2 en           # 跑 Qwen2-7B 英文主实验
#   bash scripts/train_full.sh qwen2 zh           # 跑 Qwen2-7B 中文主实验
#   bash scripts/train_full.sh chatglm3 en        # 跑 ChatGLM3-6B 英文主实验
#   CON_WEIGHT=0.0 bash scripts/train_full.sh qwen2 en   # 消融实验: w/o L_Con
# ============================================================================
set -euo pipefail

MODEL_TYPE="${1:-qwen2}"
LANG="${2:-en}"
DATA_PATH="${DATA_PATH:-data/${LANG}/task}"
CON_WEIGHT="${CON_WEIGHT:-0.02}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-2}"

DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"
SAVE_BASE="$([ -d "$DATA_DISK" ] && echo "$DATA_DISK/tacomoe_runs" || echo "$(pwd)/saved")"
MODEL_ROOT="$([ -d "$DATA_DISK" ] && echo "$DATA_DISK/models" || echo "$(pwd)/downloaded_models")"

NUM_GPUS=$(nvidia-smi -L | wc -l)
PER_GPU_BS="${PER_GPU_BS:-4}"
# 自动计算 gradient_accumulation_steps 使得总 batch size = 16（与论文一致）
GRAD_ACCUM=$(( 16 / (NUM_GPUS * PER_GPU_BS) ))
[ "$GRAD_ACCUM" -lt 1 ] && GRAD_ACCUM=1

if [ "$MODEL_TYPE" = "qwen2" ]; then
    MODEL_PATH="$MODEL_ROOT/qwen2-7b"
    TRAINABLE="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    PREC_FLAG="--bf16"
else
    MODEL_PATH="$MODEL_ROOT/chatglm3-6b"
    TRAINABLE="query_key_value,dense,dense_h_to_4h,dense_4h_to_h"
    PREC_FLAG="--fp16"
fi

TAG="${MODEL_TYPE}_${LANG}_con${CON_WEIGHT}_seed${SEED}"
OUT_DIR="${SAVE_BASE}/${TAG}"
PRED_DIR="results/${TAG}"
MASTER_PORT=$((15000 + RANDOM % 40000))

echo "============================================================"
echo " 启动 TaCoMoE 训练: model=${MODEL_TYPE}, lang=${LANG}, GPUs=${NUM_GPUS}"
echo " per_gpu_bs=${PER_GPU_BS}, grad_accum=${GRAD_ACCUM} (effective_bs=$((NUM_GPUS * PER_GPU_BS * GRAD_ACCUM)))"
echo " epochs=${EPOCHS}, con_loss_weight=${CON_WEIGHT}, seed=${SEED}"
echo " 权重保存路径: ${OUT_DIR}"
echo "============================================================"

DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=${NUM_GPUS} --master_port $MASTER_PORT run_tacomoe_all.py \
    --deepspeed src/ds.config \
    --do_train \
    --train_file "${DATA_PATH}/train.json" \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --output_dir "$OUT_DIR" \
    --overwrite_output_dir \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_train_batch_size ${PER_GPU_BS} \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --num_train_epochs ${EPOCHS} \
    --warmup_ratio 0.03 \
    --logging_steps 50 \
    --save_strategy epoch \
    --save_only_model True \
    --learning_rate 2e-4 \
    --lora_rank 16 \
    --trainable "$TRAINABLE" \
    --modules_to_save "null" \
    --lora_dropout 0.1 \
    $PREC_FLAG \
    --lora_name moelora \
    --expert_num 8 \
    --con_loss_weight ${CON_WEIGHT} \
    --seed ${SEED}

echo ">>> 训练完成！开始在测试集上生成预测 (使用单卡加载最终权重)..."
DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port $MASTER_PORT run_tacomoe_all.py \
    --do_predict \
    --test_file "${DATA_PATH}/test.json" \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --peft_path "$OUT_DIR" \
    --output_dir "$PRED_DIR" \
    --overwrite_output_dir \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_eval_batch_size 8 \
    --predict_with_generate \
    $PREC_FLAG \
    --lora_name moelora \
    --expert_num 8 \
    --seed ${SEED}

echo ">>> 计算 DiaASQ 官方评测指标..."
python tools/evaluate.py \
    --pred "${PRED_DIR}/test_predictions.json" \
    --gold "../DiaASQ/data/dataset/jsons_${LANG}/test.json" \
    --lang "${LANG}" | tee "${PRED_DIR}/metrics.txt"

echo "✅ 全部完成！评测结果已保存至: ${PRED_DIR}/metrics.txt"
