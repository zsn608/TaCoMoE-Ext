# ==============================================================================
# TaCoMoE 训练与推理启动脚本（基于 DeepSpeed）
# 用法：在项目根目录执行 `bash experiments/run_tacomoe.bash`
# ==============================================================================

# ---------- LoRA / MMoE 核心超参数 ----------
lora_rank=16                                                                # LoRA 低秩分解维度 r
lora_trainable="query_key_value,dense,dense_h_to_4h,dense_4h_to_h"          # ChatGLM3 注入 MMoELoRA 的目标线性层
#lora_trainable='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj'   # 切换为 Qwen2 时对应的目标线性层
modules_to_save="null"                                                      # 除 LoRA 外额外全量微调并保存的模块
lora_dropout=0.1                                                            # LoRA 层 Dropout 比例
LR=2e-4                                                                     # 学习率
MAX_STEPS=45000                                                             # 最大训练步数
SAVE_STEPS=5000                                                             # 每隔多少步保存一次 checkpoint
MASTER_PORT=$(shuf -n 1 -i 10000-65535)                                     # 随机分配分布式通信端口，避免冲突

# ---------- 路径与序列长度配置 ----------
model_name_or_path="resourses/chatglm3-6b"                                  # 底座预训练模型本地路径
your_data_path="data/en/task"                                               # 多任务数据集目录（含 train.json / test.json）
your_checkpopint_path="saved/chatglm3/en/task"                              # 训练权重输出目录
MAX_SOURCE_LENGTH=2048                                                      # 输入提示词最大 token 长度

DS_SKIP_CUDA_CHECK=1                                                        # 跳过 DeepSpeed 的 CUDA 版本严格校验

# ---------- 阶段 1：使用 DeepSpeed 启动 MMoELoRA 训练 ----------
deepspeed --num_gpus=1 --master_port $MASTER_PORT run_tacomoe.py \
    --deepspeed src/ds.config \
    --do_train \
    --train_file $your_data_path/train.json \
    --cache_dir $your_data_path \
    --prompt_column input \
    --response_column target \
    --overwrite_cache \
    --model_name_or_path $model_name_or_path \
    --output_dir $your_checkpopint_path \
    --overwrite_output_dir \
    --max_source_length $MAX_SOURCE_LENGTH \
    --max_target_length 512 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --max_steps ${MAX_STEPS} \
    --logging_steps 100 \
    --save_steps ${SAVE_STEPS} \
    --learning_rate $LR \
    --lora_rank ${lora_rank} \
    --trainable ${lora_trainable} \
    --modules_to_save ${modules_to_save} \
    --lora_dropout ${lora_dropout} \
    --fp16 \
    --lora_name moelora \
    --expert_num 8

# ---------- 阶段 2：加载训练好的 PEFT 权重在测试集上生成预测 ----------
deepspeed --num_gpus=1 --master_port $MASTER_PORT run_tacomoe.py \
    --do_predict \
    --test_file $your_data_path/test.json \
    --cache_dir $your_data_path \
    --overwrite_cache \
    --prompt_column input \
    --response_column target \
    --model_name_or_path $model_name_or_path \
    --peft_path $your_checkpopint_path/checkpoint-45000 \
    --output_dir results/pred/moelora/qwen_en/45000 \
    --overwrite_output_dir \
    --max_source_length $MAX_SOURCE_LENGTH \
    --max_target_length 512 \
    --per_device_eval_batch_size 4 \
    --predict_with_generate \
    --lora_name moelora \
    --expert_num 8
