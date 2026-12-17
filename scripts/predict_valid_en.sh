#!/usr/bin/env bash
# ============================================================================
# 英文开发集 (valid_quad.json, 748 条四元组任务) 确定性贪心解码预测与官方评测脚本
#
# 交付物 (默认保存在 results/qwen2_en_ep2_valid_greedy/):
#   1. test_predictions.json  : 748 条模型原始生成回答 (jsonl)
#   2. valid_pred_diaasq.json : 还原到原文 token 位置的 DiaASQ 格式预测
#   3. metrics.txt            : 官方评测指标 (Micro / Iden / Intra / Inter / NOD F1)
#
# 用法示例:
#   bash scripts/predict_valid_en.sh
#   PEFT_PATH=/path/to/qwen2_en_ep2 MODEL_PATH=/path/to/qwen2-7b bash scripts/predict_valid_en.sh
# ============================================================================
set -euo pipefail

DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"
MODEL_ROOT="$([ -d "$DATA_DISK/models" ] && echo "$DATA_DISK/models" || echo "$(pwd)/downloaded_models")"
SAVE_BASE="$([ -d "$DATA_DISK/tacomoe_runs" ] && echo "$DATA_DISK/tacomoe_runs" || echo "$(pwd)/saved")"

MODEL_PATH="${MODEL_PATH:-$MODEL_ROOT/qwen2-7b}"
PEFT_PATH="${PEFT_PATH:-$SAVE_BASE/qwen2_en_ep2}"
VALID_QUAD_FILE="${VALID_QUAD_FILE:-data/en/task/valid_quad.json}"
GOLD_VALID_FILE="${GOLD_VALID_FILE:-../DiaASQ/data/dataset/jsons_en/valid.json}"
PRED_DIR="${PRED_DIR:-results/qwen2_en_ep2_valid_greedy}"
SMOKE_DIR="${PRED_DIR}_smoke5"
EVAL_BS="${EVAL_BS:-8}"
SEED="${SEED:-42}"
MASTER_PORT=$((15000 + RANDOM % 40000))

echo "============================================================"
echo " [Check] 核对输入文件与模型权重路径"
echo "   MODEL_PATH      = ${MODEL_PATH}"
echo "   PEFT_PATH       = ${PEFT_PATH}"
echo "   VALID_QUAD_FILE = ${VALID_QUAD_FILE}"
echo "   GOLD_VALID_FILE = ${GOLD_VALID_FILE}"
echo "   PRED_DIR        = ${PRED_DIR}"
echo "============================================================"

[ -d "$MODEL_PATH" ] || { echo "ERROR: 找不到底座模型目录 $MODEL_PATH (请通过 MODEL_PATH=... 指定)"; exit 1; }
[ -f "$PEFT_PATH/adapter_model.bin" ] || [ -f "$PEFT_PATH/adapter_model.safetensors" ] || {
    echo "ERROR: 在 $PEFT_PATH 下找不到 adapter_model.bin (请上传备份权重并通过 PEFT_PATH=... 指定)"; exit 1;
}
[ -f "$VALID_QUAD_FILE" ] || { echo "ERROR: 找不到 $VALID_QUAD_FILE"; exit 1; }
[ -f "$GOLD_VALID_FILE" ] || { echo "ERROR: 找不到金标文件 $GOLD_VALID_FILE"; exit 1; }

LINE_CNT=$(wc -l < "$VALID_QUAD_FILE" | tr -d ' ')
if [ "$LINE_CNT" -ne 748 ]; then
    echo "ERROR: $VALID_QUAD_FILE 行数为 $LINE_CNT，预期应为 748 条！"
    exit 1
fi

echo ">>> [Step 1/3] 先跑前 5 条样本做贪心解码冒烟确认..."
DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port $MASTER_PORT run_tacomoe_all.py \
    --do_predict \
    --test_file "$VALID_QUAD_FILE" \
    --max_predict_samples 5 \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --peft_path "$PEFT_PATH" \
    --output_dir "$SMOKE_DIR" \
    --overwrite_output_dir \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_eval_batch_size 5 \
    --predict_with_generate \
    --bf16 \
    --lora_name moelora \
    --expert_num 8 \
    --seed ${SEED}

echo ">>> 冒烟生成的前 5 条 target 预览:"
python -c "
import json
for i, line in enumerate(open('${SMOKE_DIR}/test_predictions.json', encoding='utf-8')):
    r = json.loads(line)
    print(f'  [{i}] doc={r[\"doc_id\"]} utt={r[\"utt_id\"]} -> {r[\"target\"]}')
"

echo ">>> [Step 2/3] 开始全量运行 748 条英文开发集贪心预测 (do_sample=False, num_beams=1)..."
MASTER_PORT=$((15000 + RANDOM % 40000))
DS_SKIP_CUDA_CHECK=1 deepspeed --num_gpus=1 --master_port $MASTER_PORT run_tacomoe_all.py \
    --do_predict \
    --test_file "$VALID_QUAD_FILE" \
    --prompt_column input \
    --response_column target \
    --model_name_or_path "$MODEL_PATH" \
    --peft_path "$PEFT_PATH" \
    --output_dir "$PRED_DIR" \
    --overwrite_output_dir \
    --max_source_length 2048 \
    --max_target_length 512 \
    --per_device_eval_batch_size ${EVAL_BS} \
    --predict_with_generate \
    --bf16 \
    --lora_name moelora \
    --expert_num 8 \
    --seed ${SEED}

echo ">>> [Step 3/3] 校验生成行数并计算英文开发集 DiaASQ 官方指标..."
python -c "
import json
inp = [json.loads(l)['target'] for l in open('${VALID_QUAD_FILE}', encoding='utf-8') if l.strip()]
out = [json.loads(l)['target'] for l in open('${PRED_DIR}/test_predictions.json', encoding='utf-8') if l.strip()]
assert len(out) == 748, f'预测条数异常: {len(out)} != 748'
diff = sum(a != b for a, b in zip(inp, out))
assert diff > 0, '异常: 预测输出与输入金标 100% 相同，疑似未覆盖 target 字段！'
print(f'校验通过: 共 748 条预测，其中 {diff} 条与原始金标字符串不同（确认为模型真实生成）。')
"

python tools/evaluate.py \
    --pred "${PRED_DIR}/test_predictions.json" \
    --gold "$GOLD_VALID_FILE" \
    --lang en \
    --save_pred "${PRED_DIR}/valid_pred_diaasq.json" | tee "${PRED_DIR}/metrics.txt"

echo "============================================================"
echo "完成！请将以下 3 个文件打包下载回本地分析错例:"
echo "  1) ${PRED_DIR}/test_predictions.json"
echo "  2) ${PRED_DIR}/valid_pred_diaasq.json"
echo "  3) ${PRED_DIR}/metrics.txt"
echo "打包命令: zip -r valid_en_greedy_results.zip ${PRED_DIR}"
echo "============================================================"
