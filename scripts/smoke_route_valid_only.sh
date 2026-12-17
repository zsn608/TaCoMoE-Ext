#!/usr/bin/env bash
# ============================================================================
# 回复感知动态路由（adsr_v1_20261214）上卡首步小批冒烟脚本（严禁触碰 test.json！）
#
# 验证项（全程通过 tools/gpu_smoke_verify.py 显式异常校验，零 Python assert、零内联 python -c）：
#   1. BF16 + Gradient Checkpointing + DeepSpeed ZeRO-2 真实训练 6 步（2 × accum 8 × 6 = 96 样本，effective_bs=16），
#      由 TACOMOE_SMOKE_TELEMETRY 实时捕获归约前真实参数梯度、LoRA_B 非零翻转后动态门控各列梯度、
#      相对精度转换后第 0 步初值的权重漂移、冻结底座不变性与峰值 CUDA 显存；
#   2. 独立重载保存的 checkpoint-6，通过 TorchDispatchMode 拦截全部层的 aten.mul.Tensor 实际专家乘权，
#      核验 BF16 重载精度对齐、autocast(False/True) 零漂移、纯 reply 微批精确回退、父句替换敏感性及最长训练序列前反传显存；
#   3. 独立进程在省略 CLI --route_mode / --lora_name 下从 checkpoint-6 自动恢复配置并在 valid_quad 前 16 条完成对齐推理。
# ============================================================================
set -euo pipefail

ROUTE_MODE="${1:-C}"
if [[ "$ROUTE_MODE" != "A" && "$ROUTE_MODE" != "B" && "$ROUTE_MODE" != "C" ]]; then
    echo "ERROR: ROUTE_MODE 必须显式指定为 A / B / C，当前为: ${ROUTE_MODE}"
    exit 1
fi

DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"
MODEL_ROOT="$([ -d "$DATA_DISK/models" ] && echo "$DATA_DISK/models" || echo "$(pwd)/downloaded_models")"
SAVE_BASE="$([ -d "$DATA_DISK/tacomoe_runs" ] && echo "$DATA_DISK/tacomoe_runs" || echo "$(pwd)/saved")"

MODEL_PATH="${MODEL_PATH:-$MODEL_ROOT/qwen2-7b}"
TRAIN_FILE="${TRAIN_FILE:-data/en/task/train.json}"
VALID_QUAD_FILE="${VALID_QUAD_FILE:-data/en/task/valid_quad.json}"
GOLD_VALID_FILE="${GOLD_VALID_FILE:-../DiaASQ/data/dataset/jsons_en/valid.json}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-${SAVE_BASE}/smoke_route_${ROUTE_MODE}_${STAMP}}"
PRED_DIR="${PRED_DIR:-results/smoke_route_${ROUTE_MODE}_${STAMP}}"
TELEMETRY_FILE="${OUT_DIR}/smoke_telemetry.json"
REPORT_FILE="${OUT_DIR}/smoke_audit_report.json"
MASTER_PORT=$((15000 + RANDOM % 40000))

for p in "$TRAIN_FILE" "$VALID_QUAD_FILE" "$GOLD_VALID_FILE" "$OUT_DIR" "$PRED_DIR"; do
    if [[ "$p" == *"test"* ]]; then
        echo "FATAL: 开发期严禁访问或输出包含 test 的路径 ($p)！"
        exit 1
    fi
done
[ -d "$MODEL_PATH" ] || { echo "ERROR: 找不到底座模型目录 $MODEL_PATH"; exit 1; }
[ -f "$TRAIN_FILE" ] || { echo "ERROR: 找不到训练数据文件 $TRAIN_FILE"; exit 1; }
[ -f "$VALID_QUAD_FILE" ] || { echo "ERROR: 找不到开发集文件 $VALID_QUAD_FILE"; exit 1; }

mkdir -p "$OUT_DIR"

echo ">>> [1/3] 单卡 BF16 + ZeRO-2 + 梯度检查点 6 步训练冒烟 (route_mode=${ROUTE_MODE}, 2×8×6=96 samples)..."
TACOMOE_SMOKE_TELEMETRY="$TELEMETRY_FILE" \
DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port "$MASTER_PORT" run_tacomoe_all.py \
    --deepspeed src/ds.config \
    --do_train \
    --route_mode "$ROUTE_MODE" \
    --train_file "$TRAIN_FILE" \
    --max_train_samples 96 \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --output_dir "$OUT_DIR" \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --max_steps 6 \
    --warmup_ratio 0.03 \
    --logging_steps 1 \
    --save_steps 6 \
    --save_only_model True \
    --learning_rate 2e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --trainable "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj" \
    --modules_to_save "null" \
    --lora_dropout 0.1 \
    --bf16 \
    --lora_name moelora \
    --expert_num 8 \
    --con_loss_weight 0.02 \
    --seed 42 2>&1 | tee "${OUT_DIR}/smoke_train.log"

echo ">>> [2/3] 审计归约前真实梯度、权重漂移、BF16 重载专家乘权、纯 reply 批次、父句敏感性及最长序列显存..."
python -B tools/gpu_smoke_verify.py audit_train \
    --route-mode "$ROUTE_MODE" \
    --ckpt-dir "${OUT_DIR}/checkpoint-6" \
    --telemetry-file "$TELEMETRY_FILE" \
    --model-path "$MODEL_PATH" \
    --train-file "$TRAIN_FILE" \
    --valid-quad-file "$VALID_QUAD_FILE" \
    --expected-steps 6 \
    --report-out "$REPORT_FILE"

echo ">>> [3/3] 独立进程省略 CLI --route_mode / --lora_name 自动恢复并在 valid_quad 前 16 条做贪心推理与对齐核查..."
MASTER_PORT=$((15000 + RANDOM % 40000))
DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port "$MASTER_PORT" run_tacomoe_all.py \
    --do_predict \
    --test_file "$VALID_QUAD_FILE" \
    --max_predict_samples 16 \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --peft_path "${OUT_DIR}/checkpoint-6" \
    --output_dir "$PRED_DIR" \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_eval_batch_size 8 \
    --predict_with_generate \
    --bf16 \
    --seed 42 2>&1 | tee "${OUT_DIR}/smoke_predict16.log"

python -B tools/gpu_smoke_verify.py audit_predict \
    --pred-file "${PRED_DIR}/test_predictions.json" \
    --valid-quad-file "$VALID_QUAD_FILE" \
    --expected-count 16 \
    --report-file "$REPORT_FILE"

echo "✅ GPU 小批冒烟全部核验通过！审计报告: ${REPORT_FILE}（全程仅使用 train 与 valid_quad，零触碰 test）"
