#!/usr/bin/env bash
# ============================================================================
# 云算力平台（AutoDL / Featurize / 趋动云）一键环境配置与模型下载脚本
# 推荐镜像: PyTorch 2.2.0 / Python 3.10 / CUDA 12.1
# 推荐机型: 2 × RTX 4090 (24GB) 或 4 × RTX 4090 (24GB)（单卡 4090 也可跑）
# 用法:
#   cd TaCoMoE
#   bash scripts/cloud_setup.sh qwen2      # 下载并配置 Qwen2-7B-Instruct（首选，效果最好且稳定）
#   bash scripts/cloud_setup.sh chatglm3   # 下载并配置 ChatGLM3-6B
# ============================================================================
set -euo pipefail

MODEL_TYPE="${1:-qwen2}"
# 如果在 AutoDL 上，优先把模型和权重存在大容量的 /root/autodl-tmp 数据盘，防止系统盘爆满
DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"
if [ -d "$DATA_DISK" ]; then
    MODEL_ROOT="$DATA_DISK/models"
else
    MODEL_ROOT="$(pwd)/downloaded_models"
fi
mkdir -p "$MODEL_ROOT"

echo ">>> [1/3] 安装 Python 依赖（使用国内清华源加速）..."
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

if [ "$MODEL_TYPE" = "qwen2" ]; then
    pip install -q transformers==4.42.0 datasets==2.18.0 accelerate==0.30.1 deepspeed==0.14.4 \
        sentencepiece protobuf jieba rouge-chinese nltk tensorboardX modelscope
    echo ">>> [2/3] 从魔搭社区 (ModelScope) 高速下载 Qwen2-7B-Instruct..."
    python -c "from modelscope import snapshot_download; snapshot_download('qwen/Qwen2-7B-Instruct', local_dir='$MODEL_ROOT/qwen2-7b')"
    mkdir -p resourses
    if [ "$MODEL_ROOT/qwen2-7b" != "$(pwd)/resourses/qwen2-7b" ]; then
        rm -rf resourses/qwen2-7b_weights
        ln -s "$MODEL_ROOT/qwen2-7b" resourses/qwen2-7b_weights
    fi

    echo ">>> [3/3] 注入 TaCoMoE 定制版 modeling_qwen2.py 到 transformers 库..."
    TF_QWEN=$(python -c "import transformers.models.qwen2.modeling_qwen2 as m; print(m.__file__)")
    [ ! -f "${TF_QWEN}.orig" ] && cp "$TF_QWEN" "${TF_QWEN}.orig"
    cp resourses/qwen2-7b/modeling_qwen2.py "$TF_QWEN"
    echo "✅ Qwen2-7B-Instruct 环境与模型准备完毕！模型路径: $MODEL_ROOT/qwen2-7b"

elif [ "$MODEL_TYPE" = "chatglm3" ]; then
    pip install -q transformers==4.30.2 datasets==2.18.0 accelerate==0.26.1 deepspeed==0.13.1 \
        sentencepiece protobuf jieba rouge-chinese nltk tensorboardX cpm_kernels modelscope
    echo ">>> [2/3] 从魔搭社区 (ModelScope) 高速下载 ChatGLM3-6B..."
    python -c "from modelscope import snapshot_download; snapshot_download('ZhipuAI/chatglm3-6b', local_dir='$MODEL_ROOT/chatglm3-6b')"

    echo ">>> [3/3] 覆盖 TaCoMoE 定制版 modeling_chatglm.py..."
    cp resourses/chatglm3-6b/modeling_chatglm.py "$MODEL_ROOT/chatglm3-6b/modeling_chatglm.py"
    echo "✅ ChatGLM3-6B 环境与模型准备完毕！模型路径: $MODEL_ROOT/chatglm3-6b"
else
    echo "未知模型类型: $MODEL_TYPE (可选: qwen2 | chatglm3)"
    exit 1
fi
