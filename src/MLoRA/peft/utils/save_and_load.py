# coding=utf-8
# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
import torch

from .config import PeftType, PromptLearningConfig


def get_peft_model_state_dict(model, state_dict=None, adapter_name="default"):
    """
    Get the state dict of the Peft model.

    Args:
        model ([`PeftModel`]): The Peft model. When using torch.nn.DistributedDataParallel, DeepSpeed or FSDP,
        the model should be the underlying model/unwrapped model (i.e. model.module).
        state_dict (`dict`, *optional*, defaults to `None`):
            The state dict of the model. If not provided, the state dict of the model
        will be used.
    """
    config = model.peft_config[adapter_name]
    if state_dict is None:
        state_dict = model.state_dict()
    # TaCoMoE 定制：将 MMOELORAS 纳入 LoRA 参数过滤逻辑，仅导出名称含 "lora_" 的适配器与门控权重
    if config.peft_type in (PeftType.LORA, PeftType.ADALORA,
                            PeftType.MMOELORAS):
        # to_return = lora_state_dict(model, bias=model.peft_config.bias)
        # adapted from `https://github.com/microsoft/LoRA/blob/main/loralib/utils.py`
        # to be used directly with the state dict which is necessary when using DeepSpeed or FSDP
        bias = config.bias
        if bias == "none":  # filter out all lora parameters
            to_return = {k: state_dict[k] for k in state_dict if "lora_" in k}
        elif bias == "all":
            to_return = {k: state_dict[k] for k in state_dict if "lora_" in k or "bias" in k}
        elif bias == "lora_only":
            to_return = {}
            for k in state_dict:
                if "lora_" in k:
                    to_return[k] = state_dict[k]
                    bias_name = k.split("lora_")[0] + "bias"
                    if bias_name in state_dict:
                        to_return[bias_name] = state_dict[bias_name]
        else:
            raise NotImplementedError
        to_return = {k: v for k, v in to_return.items() if (("lora_" in k and adapter_name in k) or ("bias" in k))}

        if config.peft_type == PeftType.ADALORA:
            rank_pattern = config.rank_pattern
            if rank_pattern is not None:
                rank_pattern = {k.replace(f".{adapter_name}", ""): v for k, v in rank_pattern.items()}
                config.rank_pattern = rank_pattern
                to_return = model.resize_state_dict_by_rank_pattern(rank_pattern, to_return, adapter_name)

    elif config.peft_type == PeftType.ADAPTION_PROMPT:
        to_return = {k: state_dict[k] for k in state_dict if k.split(".")[-1].startswith("adaption_")}
    elif isinstance(config, PromptLearningConfig):
        to_return = {}
        if config.inference_mode:
            prompt_embeddings = model.prompt_encoder[adapter_name].embedding.weight
        else:
            prompt_embeddings = model.get_prompt_embedding_to_save(adapter_name)
        to_return["prompt_embeddings"] = prompt_embeddings
    else:
        raise NotImplementedError
    if model.modules_to_save is not None:
        for key, value in state_dict.items():
            if any(f"{module_name}.modules_to_save.{adapter_name}" in key for module_name in model.modules_to_save):
                to_return[key.replace("modules_to_save.", "")] = value

    to_return = {k.replace(f".{adapter_name}", ""): v for k, v in to_return.items()}
    return to_return


def _collect_tied_key_groups(model):
    """按底层 Parameter/Buffer 对象身份收集绑定别名键组（如 Expert.weight 与 Expert.mlp.weight）。"""
    by_obj = defaultdict(list)
    for name, param in model.named_parameters(remove_duplicate=False):
        by_obj[id(param)].append(name)
    for name, buf in model.named_buffers(remove_duplicate=False):
        by_obj[id(buf)].append(name)
    return [keys for keys in by_obj.values() if len(keys) > 1]


def set_peft_model_state_dict(
    model,
    peft_model_state_dict,
    adapter_name="default",
    expected_weights_sha256=None,
    actual_weights_sha256=None,
):
    """
    Set the state dict of the Peft model.
    所有键集合相等性、张量形状、有限值、绑定别名一致性及权重 SHA-256 校验均在调用
    model.load_state_dict 之前完成，确保任何异常都不会部分污染目标模型参数。
    """
    if not isinstance(peft_model_state_dict, dict) or not peft_model_state_dict:
        raise RuntimeError("Adapter state_dict must be a non-empty dict of tensors.")
    for raw_k, raw_v in peft_model_state_dict.items():
        if not isinstance(raw_k, str) or not isinstance(raw_v, torch.Tensor):
            raise RuntimeError(f"Invalid entry in adapter state_dict: key={raw_k!r}, type={type(raw_v)!r}.")

    config = model.peft_config[adapter_name]
    live_sd = model.state_dict()

    # 0. 在任何键名重写和模型修改前，精确核对序列化键集合（拦截混入的冻结底座层键或缺失键）
    if config.peft_type in (PeftType.LORA, PeftType.ADALORA, PeftType.MMOELORAS):
        if not (config.peft_type == PeftType.ADALORA and getattr(config, "rank_pattern", None) is not None):
            expected_serialized = get_peft_model_state_dict(model, state_dict=live_sd, adapter_name=adapter_name)
            raw_keys = set(peft_model_state_dict.keys())
            exp_raw_keys = set(expected_serialized.keys())
            extra_raw = sorted(raw_keys - exp_raw_keys)
            missing_raw = sorted(exp_raw_keys - raw_keys)
            if config.peft_type == PeftType.MMOELORAS and hasattr(model, "lora_gate"):
                route_mode = getattr(config, "route_mode", "A")
                if route_mode == "A":
                    leaked_dyn = [
                        k for k in extra_raw
                        if k.startswith("lora_gate.") and k != "lora_gate.GateL.weight"
                    ]
                    if leaked_dyn:
                        raise RuntimeError(
                            f"Mode A adapter cannot accept dynamic router keys: {leaked_dyn}"
                        )
                else:
                    missing_dyn = [
                        k for k in missing_raw
                        if k in {"lora_gate.sem_proj.weight", "lora_gate.fc1.weight", "lora_gate.fc2.weight"}
                    ]
                    if missing_dyn:
                        raise RuntimeError(
                            f"Dynamic route_mode={route_mode!r} checkpoint is missing router keys: {missing_dyn}"
                        )
            if extra_raw:
                raise RuntimeError(
                    f"Unexpected adapter/base-model keys in checkpoint ({adapter_name!r}): {extra_raw[:10]}"
                )
            if missing_raw:
                raise RuntimeError(
                    f"Adapter checkpoint for {adapter_name!r} is missing {len(missing_raw)} required key(s): "
                    f"{missing_raw[:10]}"
                )

    state_dict = {}
    if model.modules_to_save is not None:
        for key, value in peft_model_state_dict.items():
            if any(module_name in key for module_name in model.modules_to_save):
                for module_name in model.modules_to_save:
                    if module_name in key:
                        key = key.replace(module_name, f"{module_name}.modules_to_save.{adapter_name}")
                        break
            state_dict[key] = value
    else:
        state_dict = peft_model_state_dict

    # TaCoMoE 定制：加载 MMOELORAS 权重时，将 adapter_name 插入 "lora_" 键名中以匹配 ModuleDict 结构
    if config.peft_type in (PeftType.LORA, PeftType.ADALORA, PeftType.MMOELORAS):
        mapped_sd = {}
        for k, v in state_dict.items():
            if "lora_" in k:
                suffix = k.split("lora_")[1]
                if "." in suffix:
                    suffix_to_replace = ".".join(suffix.split(".")[1:])
                    k = k.replace(suffix_to_replace, f"{adapter_name}.{suffix_to_replace}")
                else:
                    k = f"{k}.{adapter_name}"
                mapped_sd[k] = v
            else:
                mapped_sd[k] = v
        peft_model_state_dict = mapped_sd
        if config.peft_type == PeftType.ADALORA:
            rank_pattern = config.rank_pattern
            if rank_pattern is not None:
                model.resize_modules_by_rank_pattern(rank_pattern, adapter_name)
                live_sd = model.state_dict()
    elif isinstance(config, PromptLearningConfig) or config.peft_type == PeftType.ADAPTION_PROMPT:
        peft_model_state_dict = state_dict
    else:
        raise NotImplementedError

    if config.peft_type in (PeftType.LORA, PeftType.ADALORA, PeftType.MMOELORAS):
        bias_mode = config.bias
        expected_live_keys = set()
        for k in live_sd.keys():
            if "lora_" in k and adapter_name in k:
                expected_live_keys.add(k)
                if bias_mode == "lora_only":
                    bias_name = k.split("lora_")[0] + "bias"
                    if bias_name in live_sd:
                        expected_live_keys.add(bias_name)
            elif bias_mode == "all" and "bias" in k:
                expected_live_keys.add(k)
        if model.modules_to_save is not None:
            for k in live_sd.keys():
                if any(f"{m}.modules_to_save.{adapter_name}" in k for m in model.modules_to_save):
                    expected_live_keys.add(k)

        unexpected_pre = sorted(set(peft_model_state_dict.keys()) - expected_live_keys)
        if unexpected_pre:
            raise RuntimeError(
                f"Unexpected mapped adapter keys not in target adapter parameter set ({adapter_name!r}): {unexpected_pre[:10]}"
            )
        missing_pre = sorted(expected_live_keys - set(peft_model_state_dict.keys()))
        if missing_pre:
            raise RuntimeError(
                f"Adapter checkpoint for {adapter_name!r} is missing {len(missing_pre)} required parameter(s): "
                f"{missing_pre[:10]}"
            )
        for k, v in peft_model_state_dict.items():
            if tuple(v.shape) != tuple(live_sd[k].shape):
                raise RuntimeError(
                    f"Shape mismatch for adapter key {k!r}: checkpoint {tuple(v.shape)} vs model {tuple(live_sd[k].shape)}."
                )
            if (torch.is_floating_point(v) or torch.is_complex(v)) and not bool(torch.isfinite(v).all()):
                raise RuntimeError(f"Non-finite (NaN/Inf) value detected in adapter key {k!r}.")

        # 核对绑定别名键（如 Expert.weight 与 Expert.mlp.weight）数值与精度必须完全一致
        for alias_group in _collect_tied_key_groups(model):
            present = [k for k in alias_group if k in peft_model_state_dict]
            if len(present) > 1:
                ref_k = present[0]
                ref_t = peft_model_state_dict[ref_k].detach().cpu()
                for oth_k in present[1:]:
                    oth_t = peft_model_state_dict[oth_k].detach().cpu()
                    if ref_t.dtype != oth_t.dtype or not torch.equal(ref_t, oth_t):
                        raise RuntimeError(
                            f"Conflicting tensor values or dtypes across tied parameter aliases {ref_k!r} vs {oth_k!r}."
                        )

    if config.peft_type == PeftType.MMOELORAS and hasattr(model, "lora_gate"):
        route_mode = getattr(config, "route_mode", "A")
        if route_mode not in ("A", "B", "C"):
            raise ValueError(f"Unsupported route_mode={route_mode!r} when loading MMOELORAS adapter.")
        req_common = {
            f"lora_task_embedding.{adapter_name}.weight",
            f"lora_gate.{adapter_name}.GateL.weight",
        }
        missing_common = req_common - set(peft_model_state_dict.keys())
        if missing_common:
            raise RuntimeError(f"Missing required top-level router keys: {sorted(missing_common)}")

    # 在所有结构与数值校验通过后、写回模型前，校验配对权重 SHA-256（拦截同形 B/C 错配或篡改）
    if expected_weights_sha256 is not None:
        if actual_weights_sha256 is None or actual_weights_sha256 != expected_weights_sha256:
            raise RuntimeError(
                f"Adapter weights SHA-256 mismatch for {adapter_name!r} "
                f"(route_mode={getattr(config, 'route_mode', None)!r}): "
                f"adapter_config.json expects {expected_weights_sha256}, "
                f"but adapter_model.bin has {actual_weights_sha256}."
            )

    incomp = model.load_state_dict(peft_model_state_dict, strict=False)
    if incomp.unexpected_keys:
        raise RuntimeError(f"Unexpected keys during PEFT load_state_dict: {incomp.unexpected_keys}")

    if isinstance(config, PromptLearningConfig):
        model.prompt_encoder[adapter_name].embedding.load_state_dict(
            {"weight": peft_model_state_dict["prompt_embeddings"]}, strict=True
        )
