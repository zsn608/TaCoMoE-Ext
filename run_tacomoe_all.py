# -*- coding: utf-8 -*-
"""
统一训练与预测入口（支持 Qwen2-7B-Instruct 与 ChatGLM3-6B，适配云平台单卡/多卡 RTX 4090）。

核心流程：
1. 解析模型、数据与训练参数，并根据模型路径自动识别 Qwen2 或 ChatGLM 底座；
2. 加载底座模型并挂载 PEFT 适配器（MMoELoRA / LoRA / AdaLoRA），或加载已有 checkpoint；
3. 按模型类型执行对应的多任务数据预处理（附带 task_id）；
4. 使用自定义 Seq2SeqTrainer 执行训练（含对比损失）或测试集生成预测，并保存 jsonl 结果。
"""
import json
import logging
import os
import sys

import numpy as np
import torch
import transformers
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    HfArgumentParser,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)

# 将项目根目录加入模块搜索路径，确保在任意工作目录下运行均可导入 src.*
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.MLoRA.arguments import DataTrainingArguments, ModelArguments  # noqa: E402
from src.MLoRA.peft import AdaLoraConfig, LoraConfig, MMOELoraConfigS, PeftModel, PeftType, TaskType, get_peft_model  # noqa: E402
from src.data_processor.chatglm import chatglm1_eval, chatglm1_train  # noqa: E402
from src.data_processor.collator import EvalSeq2SeqCollator, LongestSequenceCollator  # noqa: E402

logger = logging.getLogger(__name__)


def resolve_loaded_adapter_route_and_task_flag(model, model_args) -> bool:
    """
    校验已挂载/恢复的 PEFT 适配器与 CLI model_args.route_mode 的一致性，并返回实际应启用的 task_flag。
    - 若加载的是 MMOELORAS / CAUSAL_LMS，无需 CLI 重复传 --lora_name moelora 或 --route_mode，自动启用 task_flag 并回写 route_mode；
    - 若 peft_type 与 task_type 自相矛盾，或 CLI 显式指定了矛盾的 --route_mode，立即抛 ValueError。
    """
    active_cfg = getattr(model, "active_peft_config", None)
    is_mmoe_type = active_cfg is not None and (
        getattr(active_cfg, "peft_type", None) == PeftType.MMOELORAS
        or str(getattr(active_cfg, "peft_type", "")) == "MMOELORAS"
    )
    is_shared_task = active_cfg is not None and (
        getattr(active_cfg, "task_type", None) == TaskType.CAUSAL_LMS
        or str(getattr(active_cfg, "task_type", "")) == "CAUSAL_LMS"
    )
    if active_cfg is not None and (is_mmoe_type != is_shared_task):
        raise ValueError(
            f"Contradictory loaded PEFT config: peft_type={getattr(active_cfg, 'peft_type', None)!r} "
            f"and task_type={getattr(active_cfg, 'task_type', None)!r} must pair MMOELORAS <-> CAUSAL_LMS."
        )
    is_mmoe_active = bool(is_mmoe_type and is_shared_task)
    if is_mmoe_active:
        loaded_mode = getattr(active_cfg, "route_mode", "A")
        if loaded_mode not in ("A", "B", "C"):
            raise ValueError(f"Loaded adapter carries unsupported route_mode={loaded_mode!r}.")
        if model_args.route_mode is not None and model_args.route_mode != loaded_mode:
            raise ValueError(
                f"Explicit CLI --route_mode={model_args.route_mode!r} conflicts with loaded adapter "
                f"route_mode={loaded_mode!r} (peft_path={model_args.peft_path!r})."
            )
        model_args.route_mode = loaded_mode
    elif model_args.route_mode is not None:
        raise ValueError(
            f"--route_mode={model_args.route_mode!r} is only valid for MMOELORAS adapters, "
            f"got peft_type={getattr(active_cfg, 'peft_type', None)!r}."
        )
    return bool((model_args.lora_name == "moelora") or is_mmoe_active)


class SmokeTelemetryCallback(TrainerCallback):
    """
    可选冒烟遥测回调（仅当环境变量 TACOMOE_SMOKE_TELEMETRY 指定输出路径时激活，正式训练零开销）：
    在真实 DeepSpeed ZeRO-2 / BF16 / 梯度检查点训练循环内捕获归约前真实参数梯度、学习率、
    精度转换后第 0 步初值漂移、冻结底座不变性、专家乘权精度以及峰值显存。
    """

    def __init__(self, output_path: str):
        self.output_path = output_path
        self.trainer = None
        self._handles = []
        self._tracked_params = {}
        self._step0_cpu = {}
        self._step0_dtypes = {}
        self._embed_slice0 = None
        self._micro_grad_sum = {}
        self._micro_grad_max = {}
        self._micro_calls = {}
        self._all_grads_finite = True
        self._expert_dtypes = []
        self._steps = []
        self._step_begin_lr = 0.0
        self.route_mode = None

    def bind_trainer(self, trainer):
        self.trainer = trainer
        return self

    def _reset_micro_buffers(self):
        self._micro_grad_sum = {
            k: torch.zeros(p.shape, dtype=torch.float32) for k, p in self._tracked_params.items()
        }
        self._micro_grad_max = {k: 0.0 for k in self._tracked_params}
        self._micro_calls = {k: 0 for k in self._tracked_params}

    def _read_current_lr(self) -> float:
        mw = getattr(self.trainer, "model_wrapped", None)
        if mw is not None and hasattr(mw, "get_lr"):
            lrs = mw.get_lr()
            if lrs:
                return float(lrs[0])
        if hasattr(self.trainer, "_get_learning_rate"):
            try:
                return float(self.trainer._get_learning_rate())
            except Exception:
                pass
        opt = getattr(self.trainer, "optimizer", None)
        if opt is not None and getattr(opt, "param_groups", None):
            return float(opt.param_groups[0].get("lr", 0.0))
        return 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pm = self.trainer.accelerator.unwrap_model(self.trainer.model)
        ad = pm.active_adapter
        self.route_mode = getattr(pm.active_peft_config, "route_mode", "A")
        gate = pm.lora_gate[ad]
        emb_w = pm.base_model.get_input_embeddings().weight
        self._embed_slice0 = emb_w[:16, :16].detach().float().cpu().clone()
        self._embed_dtype = str(emb_w.dtype)
        self._embed_requires_grad = bool(emb_w.requires_grad)

        first_lin = None
        for _, mod in pm.named_modules():
            if mod.__class__.__name__ == "MMOELoraLinearS" and ad in getattr(mod, "lora_B", {}):
                first_lin = mod
                break
        if first_lin is None:
            raise RuntimeError("SmokeTelemetryCallback could not locate any MMOELoraLinearS module.")

        self._tracked_params = {
            "GateL": gate.GateL.weight,
            "task_emb": pm.lora_task_embedding[ad].weight,
            "lora_A_first": first_lin.lora_A[ad].loraA[0].mlp.weight,
            "lora_B_first": first_lin.lora_B[ad].loraB[0].mlp.weight,
        }
        if self.route_mode in ("B", "C"):
            self._tracked_params["P"] = gate.sem_proj.weight
            self._tracked_params["W1"] = gate.fc1.weight
            self._tracked_params["W2"] = gate.fc2.weight

        self._step0_cpu = {k: p.detach().float().cpu().clone() for k, p in self._tracked_params.items()}
        self._step0_dtypes = {k: str(p.dtype) for k, p in self._tracked_params.items()}
        self._reset_micro_buffers()

        for key, param in self._tracked_params.items():
            def _make_grad_hook(k):
                def _hook(grad):
                    if grad is None:
                        return
                    if not bool(torch.isfinite(grad).all()):
                        self._all_grads_finite = False
                    g_cpu = grad.detach().float().cpu()
                    self._micro_grad_sum[k] = self._micro_grad_sum[k] + g_cpu
                    g_max = float(g_cpu.abs().max().item())
                    if g_max > self._micro_grad_max[k]:
                        self._micro_grad_max[k] = g_max
                    self._micro_calls[k] += 1
                return _hook
            self._handles.append(param.register_hook(_make_grad_hook(key)))

        def _lin_fwd_hook(mod, f_args, f_kwargs, f_out):
            ew = f_kwargs.get("task_id", None)
            if ew is not None and len(f_args) > 0 and isinstance(f_args[0], torch.Tensor):
                a_dtype = mod.lora_A[ad].loraA[0].weight.dtype
                w_dtype = ew.to(a_dtype).dtype
                pair = (str(ew.dtype), str(a_dtype), str(w_dtype))
                if len(self._expert_dtypes) < 16:
                    self._expert_dtypes.append(pair)

        self._handles.append(first_lin.register_forward_hook(_lin_fwd_hook, with_kwargs=True))

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_begin_lr = self._read_current_lr()

    def on_step_end(self, args, state, control, **kwargs):
        pm = self.trainer.accelerator.unwrap_model(self.trainer.model)
        ad = pm.active_adapter
        lr_after = self._read_current_lr()

        grad_info = {}
        for k, g_sum in self._micro_grad_sum.items():
            if k == "W1":
                grad_info["W1_tU_accum_max"] = float(g_sum[:, :96].abs().max().item())
                grad_info["W1_diff_accum_max"] = float(g_sum[:, 96:128].abs().max().item())
                grad_info["W1_flag_accum_max"] = float(g_sum[:, 128:129].abs().max().item())
                grad_info["W1_micro_calls"] = int(self._micro_calls[k])
            else:
                grad_info[f"{k}_accum_max"] = float(g_sum.abs().max().item())
                grad_info[f"{k}_micro_max"] = float(self._micro_grad_max[k])
                grad_info[f"{k}_micro_calls"] = int(self._micro_calls[k])

        drift_info = {}
        for k, p in self._tracked_params.items():
            cur_cpu = p.detach().float().cpu()
            diff = cur_cpu - self._step0_cpu[k]
            if k == "W1":
                drift_info["W1_tU_drift_max"] = float(diff[:, :96].abs().max().item())
                drift_info["W1_diff_drift_max"] = float(diff[:, 96:128].abs().max().item())
                drift_info["W1_flag_drift_max"] = float(diff[:, 128:129].abs().max().item())
            else:
                drift_info[f"{k}_drift_max"] = float(diff.abs().max().item())

        total_b_norm = 0.0
        for _, mod in pm.named_modules():
            if mod.__class__.__name__ == "MMOELoraLinearS" and ad in getattr(mod, "lora_B", {}):
                for exp_i in range(mod.expert_num):
                    total_b_norm += float(mod.lora_B[ad].loraB[exp_i].mlp.weight.detach().float().norm().item())

        self._steps.append({
            "global_step": int(state.global_step),
            "lr_before_step": float(self._step_begin_lr),
            "lr_after_step": float(lr_after),
            "grads": grad_info,
            "drift_from_step0": drift_info,
            "post_step_total_lora_B_norm": total_b_norm,
        })
        self._reset_micro_buffers()

    def on_train_end(self, args, state, control, **kwargs):
        for h in self._handles:
            h.remove()
        self._handles.clear()

        pm = self.trainer.accelerator.unwrap_model(self.trainer.model)
        emb_w = pm.base_model.get_input_embeddings().weight
        emb_drift = float((emb_w[:16, :16].detach().float().cpu() - self._embed_slice0).abs().max().item())
        emb_grad_is_none = (emb_w.grad is None)

        peak_alloc = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        peak_resv = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0

        if self.trainer.is_world_process_zero():
            payload = {
                "route_mode": self.route_mode,
                "global_step": int(state.global_step),
                "all_grads_finite": bool(self._all_grads_finite),
                "step0_post_cast_dtypes": self._step0_dtypes,
                "embed_tokens_dtype": self._embed_dtype,
                "embed_tokens_requires_grad": self._embed_requires_grad,
                "embed_tokens_grad_is_none": emb_grad_is_none,
                "embed_tokens_max_drift": emb_drift,
                "expert_forward_dtype_triples": self._expert_dtypes,
                "peak_cuda_memory_allocated_bytes": peak_alloc,
                "peak_cuda_memory_reserved_bytes": peak_resv,
                "steps": self._steps,
                "log_history": list(state.log_history),
            }
            out_dir = os.path.dirname(os.path.abspath(self.output_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            tmp_path = f"{self.output_path}.tmp.{os.getpid()}"
            with open(tmp_path, "w", encoding="utf-8") as wf:
                json.dump(payload, wf, indent=2, ensure_ascii=False)
            os.replace(tmp_path, self.output_path)


def run():
    # -------------------- 1. 解析命令行或 JSON 配置文件参数 --------------------
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, Seq2SeqTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # 将自定义训练控制项挂载到 training_args，供下游 Trainer 读取
    training_args.batched_training = data_args.batched_training
    training_args.con_loss_weight = model_args.con_loss_weight

    # 配置日志格式与分布式进程日志级别
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    transformers.utils.logging.set_verbosity(log_level)

    set_seed(training_args.seed)

    # -------------------- 2. 加载 JSONL 数据集 --------------------
    data_files = {}
    if data_args.train_file is not None:
        data_files["train"] = data_args.train_file
    if data_args.validation_file is not None:
        data_files["validation"] = data_args.validation_file
    if data_args.test_file is not None:
        data_files["test"] = data_args.test_file

    raw_datasets = load_dataset("json", data_files=data_files, cache_dir=model_args.cache_dir)

    # -------------------- 3. 加载模型配置、分词器与底座模型 --------------------
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    # 依据模型真实 config.model_type 识别 Qwen2 分支，避免底座目录重命名导致误判
    is_qwen = (getattr(config, "model_type", None) == "qwen2")
    if is_qwen:
        # 强制使用 SDPA 注意力实现，确保经过 TaCoMoE 修改过的 Qwen2SdpaAttention 分支
        config._attn_implementation = "sdpa"
    else:
        # ChatGLM 支持的 P-Tuning v2 前缀配置项
        config.pre_seq_len = model_args.pre_seq_len
        config.prefix_projection = model_args.prefix_projection

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if training_args.bf16 else torch.float16
    if is_qwen:
        model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).cuda()
    else:
        model = AutoModel.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).cuda()

    # -------------------- 4. 挂载或恢复 PEFT（MMoELoRA / LoRA / AdaLoRA）适配器 --------------------
    if model_args.peft_path is not None:
        # 若指定了已有适配器权重路径（如评测或断点续训），直接加载并以已保存配置为准校验路由模式
        is_trainable = bool(training_args.do_train or training_args.resume_from_checkpoint is not None)
        model = PeftModel.from_pretrained(model, model_args.peft_path, is_trainable=is_trainable)
        task_flag = resolve_loaded_adapter_route_and_task_flag(model, model_args)
        if is_qwen and task_flag and hasattr(model, "_cast_adapter_modules_dtype"):
            # 对齐 BF16/FP16 训练与独立 --do_predict 重载时的适配器及门控权重精度（消除 FP32/BF16 重载乘权漂移）
            model._cast_adapter_modules_dtype(model.active_adapter, dtype)
        model = model.cuda()
        if task_flag:
            active_cfg = model.active_peft_config
            msg = (
                f"[RouteConfig] Loaded MMOELORAS adapter ({model_args.peft_path}): "
                f"route_mode={model_args.route_mode}, router_input_dim={getattr(active_cfg, 'router_input_dim', 0)}, "
                f"router_proj_dim={getattr(active_cfg, 'router_proj_dim', 32)}, adapter_dtype={dtype}"
            )
            logger.info(msg)
            print(msg)
    else:
        target_modules = model_args.trainable.split(",")
        modules_to_save = model_args.modules_to_save.split(",") if model_args.modules_to_save != "null" else None
        kwargs = {}
        if model_args.lora_name == "adalora":
            if model_args.route_mode is not None:
                raise ValueError("--route_mode cannot be set when lora_name='adalora'.")
            TargetLoraConfig, task_type = AdaLoraConfig, TaskType.CAUSAL_LM
        elif model_args.lora_name == "moelora":
            # TaCoMoE 核心：使用 MMOELoraConfigS（带任务与可选回复感知路由的混合专家 LoRA）
            resolved_mode = model_args.route_mode if model_args.route_mode is not None else "A"
            if resolved_mode not in ("A", "B", "C"):
                raise ValueError(f"Unsupported --route_mode={resolved_mode!r}; expected 'A', 'B', or 'C'.")
            model_args.route_mode = resolved_mode
            TargetLoraConfig = MMOELoraConfigS
            kwargs = {
                "task_num": model_args.task_num,
                "task_embedding_dim": model_args.task_embedding_dim,
                "expert_num": model_args.expert_num,
                "route_mode": resolved_mode,
            }
            task_type = TaskType.CAUSAL_LMS
        else:
            if model_args.route_mode is not None:
                raise ValueError("--route_mode cannot be set when lora_name='lora'.")
            TargetLoraConfig, task_type = LoraConfig, TaskType.CAUSAL_LM

        peft_config = TargetLoraConfig(
            task_type=task_type,
            target_modules=target_modules,
            inference_mode=False,
            r=model_args.lora_rank,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            modules_to_save=modules_to_save,
            **kwargs,
        )
        model = get_peft_model(model, peft_config)
        task_flag = resolve_loaded_adapter_route_and_task_flag(model, model_args)
        if is_qwen and task_flag and hasattr(model, "_cast_adapter_modules_dtype"):
            model._cast_adapter_modules_dtype(model.active_adapter, dtype)
        model = model.cuda()
        if task_flag:
            active_cfg = model.active_peft_config
            print(
                f"[RouteConfig] Initialized new MMOELORAS adapter: "
                f"route_mode={active_cfg.route_mode}, router_input_dim={active_cfg.router_input_dim}, "
                f"router_proj_dim={active_cfg.router_proj_dim}, adapter_dtype={dtype}"
            )

    model.print_trainable_parameters()

    # -------------------- 5. 构造并执行数据预处理 --------------------
    depart_flag = False
    prefix = data_args.source_prefix or ""

    if training_args.do_train:
        column_names = raw_datasets["train"].column_names
    elif training_args.do_eval:
        column_names = raw_datasets["validation"].column_names
    elif training_args.do_predict:
        column_names = raw_datasets["test"].column_names
    else:
        return

    if is_qwen:
        from src.data_processor.qwen import qwen2_eval, qwen2_train

        preprocess_function_train = qwen2_train(
            data_args, model_args, data_args.prompt_column, data_args.response_column,
            data_args.history_column, prefix, tokenizer, task_flag, depart_flag
        )
        preprocess_function_eval = qwen2_eval(
            data_args, model_args, data_args.prompt_column, data_args.response_column,
            data_args.history_column, prefix, tokenizer, task_flag, depart_flag
        )
    else:
        preprocess_function_train = chatglm1_train(
            data_args, model_args, data_args.prompt_column, data_args.response_column,
            data_args.history_column, prefix, tokenizer, task_flag, depart_flag
        )
        preprocess_function_eval = chatglm1_eval(
            data_args, model_args, data_args.prompt_column, data_args.response_column,
            data_args.history_column, prefix, tokenizer, task_flag, depart_flag
        )

    train_dataset = eval_dataset = predict_dataset = None
    if training_args.do_train:
        train_dataset = raw_datasets["train"]
        if data_args.max_train_samples is not None:
            train_dataset = train_dataset.select(range(min(len(train_dataset), data_args.max_train_samples)))
        with training_args.main_process_first(desc="train dataset map"):
            train_dataset = train_dataset.map(
                preprocess_function_train, batched=True, num_proc=data_args.preprocessing_num_workers,
                remove_columns=column_names, load_from_cache_file=False
            )
        train_dataset.set_format("torch")

    if training_args.do_eval:
        eval_dataset = raw_datasets["validation"]
        if data_args.max_eval_samples is not None:
            eval_dataset = eval_dataset.select(range(min(len(eval_dataset), data_args.max_eval_samples)))
        with training_args.main_process_first(desc="eval dataset map"):
            eval_dataset = eval_dataset.map(
                preprocess_function_eval, batched=True, batch_size=500,
                remove_columns=column_names, load_from_cache_file=False
            )

    if training_args.do_predict:
        predict_dataset = raw_datasets["test"]
        if data_args.max_predict_samples is not None:
            predict_dataset = predict_dataset.select(range(min(len(predict_dataset), data_args.max_predict_samples)))
        with training_args.main_process_first(desc="predict dataset map"):
            predict_dataset = predict_dataset.map(
                preprocess_function_eval, batched=True, batch_size=500,
                remove_columns=column_names, load_from_cache_file=False
            )
        predict_dataset.set_format("torch")

    # -------------------- 6. 构造 DataCollator 与自定义 Seq2SeqTrainer --------------------
    label_pad_token_id = -100 if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id
    require_reply_meta = bool(is_qwen and task_flag)
    if training_args.do_train:
        # 训练阶段使用动态最长序列右填充整理器，分离并堆叠 task_id 与 reply_meta
        data_collator = LongestSequenceCollator(
            tokenizer, task_flag, depart_flag, require_reply_meta=require_reply_meta
        )
    else:
        if is_qwen:
            # 因果语言模型批量生成时单次左填充，并隔离堆叠 task_id 与 reply_meta
            tokenizer.padding_side = "left"
            data_collator = EvalSeq2SeqCollator(
                tokenizer,
                model=model,
                label_pad_token_id=label_pad_token_id,
                pad_to_multiple_of=None,
                padding=True,
                task_flag=task_flag,
                require_reply_meta=require_reply_meta,
            )
        else:
            data_collator = DataCollatorForSeq2Seq(
                tokenizer, model=model, label_pad_token_id=label_pad_token_id,
                pad_to_multiple_of=None, padding=False
            )

    from src.MLoRA.trainer_seq2seq import Seq2SeqTrainer

    training_args.generation_max_length = training_args.generation_max_length or data_args.val_max_target_length
    trainer_extra = {} if is_qwen else {"save_prefixencoder": model_args.pre_seq_len is not None}
    smoke_telemetry_path = os.environ.get("TACOMOE_SMOKE_TELEMETRY", "").strip()
    smoke_cb = SmokeTelemetryCallback(smoke_telemetry_path) if (training_args.do_train and smoke_telemetry_path) else None

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[smoke_cb] if smoke_cb is not None else None,
        **trainer_extra,
    )
    if smoke_cb is not None:
        smoke_cb.bind_trainer(trainer)

    # -------------------- 7. 执行训练 --------------------
    if training_args.do_train:
        # 开启梯度检查点以节省显存，并确保输入 embedding 需要梯度以支持 PEFT 反向传播
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()

    # -------------------- 8. 执行测试集生成预测并落盘 --------------------
    if training_args.do_predict:
        with open(data_args.test_file, "r", encoding="utf-8") as f_in:
            list_test_samples = [json.loads(line) for line in f_in if line.strip()]
        if data_args.max_predict_samples is not None:
            list_test_samples = list_test_samples[:data_args.max_predict_samples]
        if len(predict_dataset) != len(list_test_samples):
            raise RuntimeError(
                f"Predict dataset row count ({len(predict_dataset)}) != raw input JSONL count ({len(list_test_samples)}). "
                f"Silent row skipping or misaligned filtering is forbidden."
            )
        # 统一使用确定性贪心解码（关闭随机采样及底座 generation_config 默认采样项），消除对照实验随机波动
        for m in (model, getattr(model, "base_model", None)):
            gc = getattr(m, "generation_config", None)
            if gc is not None:
                gc.do_sample = False
                gc.temperature = None
                gc.top_p = None
                gc.top_k = None
        predict_results = trainer.predict(
            predict_dataset,
            metric_key_prefix="predict",
            max_new_tokens=data_args.max_target_length,
            do_sample=False,
            num_beams=1,
        )
        if trainer.is_world_process_zero() and training_args.predict_with_generate:
            # 注意：trainer_seq2seq.py 的 prediction_step 已切掉了输入 prompt 部分，仅保留新生成 token
            preds = np.where(predict_results.predictions != -100, predict_results.predictions, tokenizer.pad_token_id)
            predictions = [
                s.strip() for s in tokenizer.batch_decode(preds, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            ]
            if len(predictions) != len(list_test_samples) or len(predictions) != len(predict_dataset):
                raise RuntimeError(
                    f"Decoded prediction count ({len(predictions)}) != expected sample count ({len(list_test_samples)})."
                )

            os.makedirs(training_args.output_dir, exist_ok=True)
            out_file = os.path.join(training_args.output_dir, "test_predictions.json")
            with open(out_file, "w", encoding="utf-8") as writer:
                for idx, p in enumerate(predictions):
                    samp = list_test_samples[idx]
                    samp["target"] = p  # 用模型预测文本覆盖 target 字段，便于后续 tools/evaluate.py 评测
                    writer.write(json.dumps(samp, ensure_ascii=False) + "\n")
            print("Saved predictions to:", out_file)


if __name__ == "__main__":
    run()
