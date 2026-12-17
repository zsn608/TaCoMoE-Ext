"""
TaCoMoE 命令行与配置参数定义模块。

包含两类 dataclass：
1. ModelArguments：底座模型路径、PEFT/MMoELoRA 超参数（秩 r、专家数、任务数、任务嵌入维度）、
   对比损失权重 con_loss_weight 等；
2. DataTrainingArguments：数据文件路径、输入/输出最大长度、采样截断数量及解码相关配置。
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    """模型加载、PEFT（LoRA / AdaLoRA / MMoELoRA）与 TaCoMoE 专属超参数。"""

    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    lora_name: Optional[str] = field(
        default="lora", metadata={"help": "LoRA Type"}
    )
    ptuning_checkpoint: str = field(
        default=None, metadata={"help": "Path to p-tuning v2 checkpoints"}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": (
                "Will use the token generated when running `huggingface-cli login` (necessary to use this script "
                "with private models)."
            )
        },
    )
    resize_position_embeddings: Optional[bool] = field(
        default=None,
        metadata={
            "help": (
                "Whether to automatically resize the position embeddings if `max_source_length` exceeds "
                "the model's position embeddings."
            )
        },
    )
    # ---------- 量化与 P-Tuning v2 前缀配置 ----------
    quantization_bit: Optional[int] = field(
        default=None
    )
    pre_seq_len: Optional[int] = field(
        default=None
    )
    prefix_projection: bool = field(
        default=False
    )

    # ---------- LoRA / MMoELoRA 核心超参数 ----------
    trainable: Optional[str] = field(default="q_proj,v_proj")        # 注入 LoRA 的目标线性层名称（逗号分隔）
    lora_rank: Optional[int] = field(default=8)                      # LoRA 低秩分解维度 r
    lora_dropout: Optional[float] = field(default=0.1)               # LoRA 分支的 Dropout 比率
    lora_alpha: Optional[float] = field(default=32.)                 # LoRA 缩放因子 alpha（实际缩放为 alpha / r）
    modules_to_save: Optional[str] = field(default='embed_tokens,lm_head')  # 除适配器外额外全量训练并保存的模块
    debug_mode: Optional[bool] = field(default=False)
    peft_path: Optional[str] = field(default=None)                   # 已训练 PEFT checkpoint 路径（用于推理或续训）

    # ---------- TaCoMoE 任务感知混合专家（MoE）与对比损失超参数 ----------
    task_num: Optional[int] = field(default=16)                      # 多任务数量（用于初始化任务嵌入表）
    task_embedding_dim: Optional[int] = field(default=64)            # 任务嵌入向量维度（输入给路由器 Gate）
    expert_num: Optional[int] = field(default=4)                     # 每个 MMoELoRA 层中的专家分支数 N
    knowledge_r: Optional[int] = field(default=8)                    # 扩展实验遗留参数：知识专家秩
    kmoe_path: Optional[str] = field(default="m_saved/lora-0725/checkpoint-8000")
    freeze: Optional[bool] = field(default=False)
    department: Optional[bool] = field(default=False)                # 历史医疗多任务遗留开关（科室/实体特征）
    depart_num: Optional[int] = field(default=16)
    entity_num: Optional[int] = field(default=26)
    bias_weight: Optional[float] = field(default=1)
    con_loss_weight: Optional[float] = field(default=0.02, metadata={"help": "Weight lambda for expert contrastive loss (set 0.0 for w/o L_Con ablation)."})  # 专家对比损失权重 λ，设为 0 可做消融实验
    route_mode: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Reply-aware routing mode: None (unspecified; infer from loaded adapter or default to 'A' for legacy), "
                "or explicit 'A' (task-only), 'B' (task+current), 'C' (task+current+parent)."
            )
        },
    )


@dataclass
class DataTrainingArguments:
    """数据集路径、字段名、最大序列长度与评估生成参数。"""
    batched_training: bool = field(
        default=False, metadata={"help": "Use the batched training."}
    )

    lang: Optional[str] = field(default=None, metadata={"help": "Language id for summarization."})

    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    prompt_column: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the column in the datasets containing the full texts (for summarization)."},
    )
    response_column: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the column in the datasets containing the summaries (for summarization)."},
    )
    history_column: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the column in the datasets containing the history of chat."},
    )
    train_file: Optional[str] = field(
        default=None, metadata={"help": "The input training data file (a jsonlines or csv file)."}
    )
    validation_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "An optional input evaluation data file to evaluate the metrics (rouge) on (a jsonlines or csv file)."
            )
        },
    )
    test_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "An optional input test data file to evaluate the metrics (rouge) on (a jsonlines or csv file)."
        },
    )
    overwrite_cache: bool = field(
        default=True, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    max_source_length: Optional[int] = field(
        default=1024,
        metadata={
            "help": (
                "The maximum total input sequence length after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    max_target_length: Optional[int] = field(
        default=128,
        metadata={
            "help": (
                "The maximum total sequence length for target text after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    val_max_target_length: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "The maximum total sequence length for validation target text after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded. Will default to `max_target_length`."
                "This argument is also used to override the ``max_length`` param of ``model.generate``, which is used "
                "during ``evaluate`` and ``predict``."
            )
        },
    )
    pad_to_max_length: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to pad all samples to model maximum sentence length. "
                "If False, will pad the samples dynamically when batching to the maximum length in the batch. More "
                "efficient on GPU but very bad for TPU."
            )
        },
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )
    max_predict_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of prediction examples to this "
                "value if set."
            )
        },
    )
    num_beams: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Number of beams to use for evaluation. This argument will be passed to ``model.generate``, "
                "which is used during ``evaluate`` and ``predict``."
            )
        },
    )
    ignore_pad_token_for_loss: bool = field(
        default=True,
        metadata={
            "help": "Whether to ignore the tokens corresponding to padded labels in the loss computation or not."
        },
    )
    source_prefix: Optional[str] = field(
        default="", metadata={"help": "A prefix to add before every source text (useful for T5 models)."}
    )

    forced_bos_token: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "The token to force as the first generated token after the decoder_start_token_id."
                "Useful for multilingual models like mBART where the first generated token"
                "needs to be the target language token (Usually it is the target language token)"
            )
        },
    )

    

    def __post_init__(self):
        # 校验至少提供数据集名或本地数据文件，并检查文件后缀合法性
        if self.dataset_name is None and self.train_file is None and self.validation_file is None and self.test_file is None:
            raise ValueError("Need either a dataset name or a training/validation/test file.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json"], "`train_file` should be a csv or a json file."
            if self.validation_file is not None:
                extension = self.validation_file.split(".")[-1]
                assert extension in ["csv", "json"], "`validation_file` should be a csv or a json file."
        # 若未单独指定验证集生成长度，则默认复用 max_target_length
        if self.val_max_target_length is None:
            self.val_max_target_length = self.max_target_length

