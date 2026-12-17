#!/usr/bin/env bash
# ============================================================================
# 2 分钟冒烟测试脚本（租好卡后第一步必跑！验证训练 -> 保存 -> 推理 -> 评测全流程 0 报错）
# 用法:
#   bash scripts/smoke_test.sh qwen2
#   bash scripts/smoke_test.sh chatglm3
# ============================================================================
set -euo pipefail

MODEL_TYPE="${1:-qwen2}"
DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"
MODEL_ROOT="$([ -d "$DATA_DISK" ] && echo "$DATA_DISK/models" || echo "$(pwd)/downloaded_models")"

if [ "$MODEL_TYPE" = "qwen2" ]; then
    MODEL_PATH="$MODEL_ROOT/qwen2-7b"
    TRAINABLE="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    PREC_FLAG="--bf16"
else
    MODEL_PATH="$MODEL_ROOT/chatglm3-6b"
    TRAINABLE="query_key_value,dense,dense_h_to_4h,dense_4h_to_h"
    PREC_FLAG="--fp16"
fi

OUT_DIR="saved/smoke_${MODEL_TYPE}"
PRED_DIR="results/smoke_${MODEL_TYPE}"
MASTER_PORT=$((15000 + RANDOM % 40000))

echo ">>> [1/3] 运行 10 步微调冒烟测试 (${MODEL_TYPE})..."
DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port $MASTER_PORT run_tacomoe_all.py \
    --deepspeed src/ds.config \
    --do_train \
    --train_file data/en/task/train.json \
    --max_train_samples 64 \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --output_dir "$OUT_DIR" \
    --overwrite_output_dir \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --max_steps 10 \
    --logging_steps 2 \
    --save_steps 10 \
    --learning_rate 2e-4 \
    --lora_rank 16 \
    --trainable "$TRAINABLE" \
    --modules_to_save "null" \
    --lora_dropout 0.1 \
    $PREC_FLAG \
    --lora_name moelora \
    --expert_num 8

echo ">>> [2/3] 运行 16 条测试样本生成预测..."
DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port $MASTER_PORT run_tacomoe_all.py \
    --do_predict \
    --test_file data/en/task/test.json \
    --max_predict_samples 16 \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --peft_path "$OUT_DIR/checkpoint-10" \
    --output_dir "$PRED_DIR" \
    --overwrite_output_dir \
    --max_source_length 2048 \
    --max_target_length 256 \
    --per_device_eval_batch_size 4 \
    --predict_with_generate \
    $PREC_FLAG \
    --lora_name moelora \
    --expert_num 8

echo ">>> [3/3] 运行 DiaASQ 评测脚本验证闭环..."
python tools/evaluate.py \
    --pred "$PRED_DIR/test_predictions.json" \
    --gold ../DiaASQ/data/dataset/jsons_en/test.json \
    --lang en

echo "🎉 冒烟测试全部通过！现在可以放心启动全量训练 scripts/train_full.sh 了！"
