# -*- encoding: utf-8 -*-
"""
TaCoMoE 顶层启动入口脚本。

通过 HuggingFace HfArgumentParser 解析模型参数（ModelArguments）、数据参数（DataTrainingArguments）
以及 Seq2Seq 训练参数（Seq2SeqTrainingArguments），并调用 src.MLoRA.main.main 执行训练或推理。
"""
import os
# 指定默认可见的 GPU 编号（DeepSpeed 启动时也可由外部环境变量覆盖）
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

from src.MLoRA.main import main
from transformers import HfArgumentParser, Seq2SeqTrainingArguments
from src.MLoRA.arguments import ModelArguments, DataTrainingArguments


if __name__ == "__main__":
    # 组装三组命令行/JSON 参数解析器，并交由主流程执行
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, Seq2SeqTrainingArguments))
    main(parser)

