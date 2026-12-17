#!/usr/bin/env bash
# ============================================================================
# 回复感知动态路由第一阶段（adsr_v1_20261214）A / B / C 独立 4-Epoch 训练脚本
#
# 冻结契约：
#   - 显式传入 ROUTE_MODE (A | B | C)，第一阶段正式协议仅注册英文（en），从同一预训练底座新建适配器
#   - 单卡微批 2 × 梯度累积 8（effective_bs = 16），连续 4 Epochs，WarmupDecayLR (lr=2e-4, warmup=0.03)
#   - rank=16, lora_alpha=32, dropout=0.1, expert_num=8, con_loss_weight=0.02, bf16, seed=42
#   - 训前校验 train.json LF SHA-256 白名单并生成 run_manifest.json；
#     训后按 ^checkpoint-(\d+)$ 数值升序与 round(epoch) 校验完整 [1..4] 轮次并签发 training_manifest.json
#   - 严禁在任何阶段读取或运行 test 数据集！
#
# 用法:
#   bash scripts/train_route_abc.sh A en 42
#   bash scripts/train_route_abc.sh B en 42
#   bash scripts/train_route_abc.sh C en 42
# ============================================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "用法: bash scripts/train_route_abc.sh <A|B|C> [en] [seed]"
    exit 1
fi

ROUTE_MODE="$1"
LANG="${2:-en}"
SEED="${3:-42}"

if [[ "$ROUTE_MODE" != "A" && "$ROUTE_MODE" != "B" && "$ROUTE_MODE" != "C" ]]; then
    echo "ERROR: ROUTE_MODE 必须为 A / B / C，收到: ${ROUTE_MODE}"
    exit 1
fi
if [[ "$LANG" != "en" ]]; then
    echo "ERROR: 第一阶段冻结协议仅注册英文数据集 (LANG=en)，收到: ${LANG}"
    exit 1
fi

EPOCHS=4
PER_GPU_BS=2
GRAD_ACCUM=8
CON_WEIGHT="0.02"

DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"
SAVE_BASE="$([ -d "$DATA_DISK" ] && echo "$DATA_DISK/tacomoe_runs" || echo "$(pwd)/saved")"
MODEL_ROOT="$([ -d "$DATA_DISK/models" ] && echo "$DATA_DISK/models" || echo "$(pwd)/downloaded_models")"

MODEL_PATH="${MODEL_PATH:-$MODEL_ROOT/qwen2-7b}"
TRAIN_FILE="${TRAIN_FILE:-data/en/task/train.json}"
TAG="qwen2_${LANG}_route${ROUTE_MODE}_ep${EPOCHS}_seed${SEED}"
OUT_DIR="${OUT_DIR:-${SAVE_BASE}/${TAG}}"
MASTER_PORT=$((15000 + RANDOM % 40000))

if [[ "$TRAIN_FILE" == *"test"* || "$OUT_DIR" == *"test"* ]]; then
    echo "FATAL: 训练脚本禁止读取或命名包含 test 的路径！"
    exit 1
fi
if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: 找不到底座模型目录 $MODEL_PATH"
    exit 1
fi
if [ ! -f "$TRAIN_FILE" ]; then
    echo "ERROR: 找不到训练数据文件 $TRAIN_FILE"
    exit 1
fi
if [ -d "$OUT_DIR" ] && [ "${ALLOW_OVERWRITE:-0}" != "1" ]; then
    echo "ERROR: 输出目录 $OUT_DIR 已存在！为防止覆盖既有实验，请更换目录或显式设 ALLOW_OVERWRITE=1。"
    exit 1
fi

mkdir -p "$OUT_DIR"

python -B tools/route_artifact_mgr.py pre_train \
    --route-mode "$ROUTE_MODE" \
    --lang "$LANG" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --per-gpu-bs "$PER_GPU_BS" \
    --grad-accum "$GRAD_ACCUM" \
    --con-weight "$CON_WEIGHT" \
    --train-file "$TRAIN_FILE" \
    --out-dir "$OUT_DIR"

echo "============================================================"
echo " 启动 A/B/C 回复感知路由训练 (严禁自动运行 test)"
echo "   ROUTE_MODE = ${ROUTE_MODE}"
echo "   LANG       = ${LANG}"
echo "   SEED       = ${SEED}"
echo "   BATCH      = 1 GPU × ${PER_GPU_BS} × accum ${GRAD_ACCUM} (effective 16)"
echo "   EPOCHS     = ${EPOCHS} (save_strategy=epoch)"
echo "   OUT_DIR    = ${OUT_DIR}"
echo "============================================================"

DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port "$MASTER_PORT" run_tacomoe_all.py \
    --deepspeed src/ds.config \
    --do_train \
    --route_mode "$ROUTE_MODE" \
    --train_file "$TRAIN_FILE" \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --output_dir "$OUT_DIR" \
    --overwrite_output_dir \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_train_batch_size "$PER_GPU_BS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --num_train_epochs "$EPOCHS" \
    --warmup_ratio 0.03 \
    --logging_steps 50 \
    --save_strategy epoch \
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
    --con_loss_weight "$CON_WEIGHT" \
    --seed "$SEED" 2>&1 | tee "${OUT_DIR}/train.log"

python -B tools/route_artifact_mgr.py finalize_train \
    --route-mode "$ROUTE_MODE" \
    --lang "$LANG" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --out-dir "$OUT_DIR" \
    --train-file "$TRAIN_FILE"

echo "✅ 训练与检查点溯源校验完成！请使用独立进程评估英文开发集: bash scripts/eval_route_valid.sh ${ROUTE_MODE} ${OUT_DIR} ${LANG} ${SEED}"
