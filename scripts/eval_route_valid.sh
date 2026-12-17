#!/usr/bin/env bash
# ============================================================================
# 回复感知动态路由第一阶段（adsr_v1_20261214）独立英文开发集（valid）贪心评估脚本
#
# 冻结契约：
#   - 严禁读取任何 test.json！仅在已注册 SHA-256 白名单的英文 valid_quad.json (748 条) 与 DiaASQ valid.json (100 对话) 上评估
#   - 通过 tools/route_artifact_mgr.py plan_eval 执行盘前预检：
#       * 若传入训练父目录，即使根目录含 adapter_config.json 也始终优先枚举 ^checkpoint-(\d+)$ 子目录并按步数整数升序排列；
#       * 拒绝裸根目录适配器；传入单个 checkpoint-<step> 时从 trainer_state.json 读取 round(epoch) 真实轮次命名 ep{epoch}_checkpoint-{step}；
#       * 所有配置、路由模式与权重 SHA-256 与 training_manifest.json 交叉核验无误后才创建输出目录
#   - 每轮推理与官方计分结束后调用 finalize_eval 严格核对 748 条预测完整性/顺序并签发 prediction_manifest.json
#
# 用法:
#   bash scripts/eval_route_valid.sh C /root/autodl-tmp/tacomoe_runs/qwen2_en_routeC_ep4_seed42 en 42
# ============================================================================
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "用法: bash scripts/eval_route_valid.sh <EXPECTED_MODE: A|B|C> <RUN_OR_CKPT_DIR> [en] [seed]"
    exit 1
fi

EXPECTED_MODE="$1"
TARGET_DIR="$2"
LANG="${3:-en}"
SEED="${4:-42}"

if [[ "$EXPECTED_MODE" != "A" && "$EXPECTED_MODE" != "B" && "$EXPECTED_MODE" != "C" ]]; then
    echo "ERROR: EXPECTED_MODE 必须为 A / B / C，收到: ${EXPECTED_MODE}"
    exit 1
fi
if [[ "$LANG" != "en" ]]; then
    echo "ERROR: 第一阶段冻结开发集评估仅注册英文 (LANG=en)，收到: ${LANG}"
    exit 1
fi

DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"
MODEL_ROOT="$([ -d "$DATA_DISK/models" ] && echo "$DATA_DISK/models" || echo "$(pwd)/downloaded_models")"
MODEL_PATH="${MODEL_PATH:-$MODEL_ROOT/qwen2-7b}"

VALID_QUAD_FILE="${VALID_QUAD_FILE:-data/en/task/valid_quad.json}"
GOLD_VALID_FILE="${GOLD_VALID_FILE:-../DiaASQ/data/dataset/jsons_en/valid.json}"
OUT_ROOT="${OUT_ROOT:-results/valid_route_${LANG}_seed${SEED}_mode${EXPECTED_MODE}}"
ALLOW_OVERWRITE_FLAG="${ALLOW_OVERWRITE:-0}"

if [[ "$VALID_QUAD_FILE" == *"test"* || "$GOLD_VALID_FILE" == *"test"* || "$OUT_ROOT" == *"test"* ]]; then
    echo "FATAL: 开发集评估脚本严禁传入任何包含 test 的路径！"
    exit 1
fi
[ -d "$MODEL_PATH" ] || { echo "ERROR: 找不到底座模型目录 $MODEL_PATH"; exit 1; }
[ -f "$VALID_QUAD_FILE" ] || { echo "ERROR: 找不到开发集提示文件 $VALID_QUAD_FILE"; exit 1; }
[ -f "$GOLD_VALID_FILE" ] || { echo "ERROR: 找不到开发集金标文件 $GOLD_VALID_FILE"; exit 1; }

PLAN_TSV="$(mktemp "${TMPDIR:-/tmp}/tacomoe_eval_plan.XXXXXX.tsv")"
cleanup_plan() {
    rm -f "$PLAN_TSV"
}
trap cleanup_plan EXIT

# 1. 盘前完整预检（尚未创建任何 pred_dir；任何模式冲突、哈希不符、缺轮或裸根目录均在此步直接失败）
python -B tools/route_artifact_mgr.py plan_eval \
    --expected-mode "$EXPECTED_MODE" \
    --target-dir "$TARGET_DIR" \
    --lang "$LANG" \
    --seed "$SEED" \
    --valid-quad-file "$VALID_QUAD_FILE" \
    --gold-valid-file "$GOLD_VALID_FILE" \
    --out-root "$OUT_ROOT" \
    --allow-overwrite "$ALLOW_OVERWRITE_FLAG" \
    --plan-tsv "$PLAN_TSV"

TOTAL_ITEMS="$(wc -l < "$PLAN_TSV" | tr -d ' ')"
if [ "$TOTAL_ITEMS" -lt 1 ]; then
    echo "ERROR: 评估计划为空！"
    exit 1
fi

mkdir -p "$OUT_ROOT"

idx=0
while IFS=$'\t' read -r ep step ckpt pred_dir; do
    pred_dir="${pred_dir%$'\r'}"
    [ -n "$ep" ] || continue
    idx=$((idx + 1))
    mkdir -p "$pred_dir"

    MASTER_PORT=$((15000 + RANDOM % 40000))
    echo ">>> [${idx}/${TOTAL_ITEMS}] 评估 Epoch ${ep} (step ${step}): ${ckpt} -> ${pred_dir} ..."
    DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port "$MASTER_PORT" run_tacomoe_all.py \
        --do_predict \
        --route_mode "$EXPECTED_MODE" \
        --test_file "$VALID_QUAD_FILE" \
        --prompt_column input \
        --response_column target \
        --model_name_or_path "$MODEL_PATH" \
        --peft_path "$ckpt" \
        --output_dir "$pred_dir" \
        --overwrite_output_dir \
        --max_source_length 2048 \
        --max_target_length 512 \
        --per_device_eval_batch_size 8 \
        --predict_with_generate \
        --bf16 \
        --lora_name moelora \
        --expert_num 8 \
        --seed "$SEED" 2>&1 | tee "${pred_dir}/predict.log"

    python -B tools/evaluate.py \
        --pred "${pred_dir}/test_predictions.json" \
        --gold "$GOLD_VALID_FILE" \
        --lang "$LANG" \
        --save_pred "${pred_dir}/valid_pred_diaasq.json" | tee "${pred_dir}/metrics.txt"

    python -B tools/route_artifact_mgr.py finalize_eval \
        --expected-mode "$EXPECTED_MODE" \
        --lang "$LANG" \
        --seed "$SEED" \
        --epoch "$ep" \
        --step "$step" \
        --ckpt-dir "$ckpt" \
        --valid-quad-file "$VALID_QUAD_FILE" \
        --gold-valid-file "$GOLD_VALID_FILE" \
        --pred-dir "$pred_dir"
done < "$PLAN_TSV"

echo "✅ 全部开发集 checkpoint 评估与 748 条完整性溯源核验通过！输出根目录: ${OUT_ROOT}"
