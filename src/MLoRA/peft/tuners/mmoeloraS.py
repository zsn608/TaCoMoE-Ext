# -*- encoding: utf-8 -*-
"""
TaCoMoE 核心组件：共享门控版 MMoELoRA（MMOELoraS）。

相较于基础版 mmoelora.py 的三点核心改动：
1. 外部共享路由：每层 MMOELoraLinearS 直接接收外层（PeftModelForCausalLMShared）计算好的
   expert_weight（通过 task_id 参数传入），避免各层重复路由；
2. 向量化多专家并行计算：将所有专家的 A/B 权重拼接后一次矩阵乘完成前向，同时兼容 ChatGLM
   的 (seq, batch, dim) 与 Qwen2 的 (batch, seq, dim) 两种张量布局（batch_first）；
3. 返回各专家的中间低维隐表示 E，供底座模型与 Trainer 聚合计算专家对比损失（Contrastive Loss）。
"""
import re
import importlib
import warnings
from dataclasses import dataclass, field
from typing import Optional
from .mmoelora import MMOELoraModel, MMOELoraLinear, MMOELoraLayer
from .lora import LoraConfig
import torch
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from ..utils import _get_submodules, transpose, PeftType
import torch.optim as optim
def is_bnb_available():
    return importlib.util.find_spec("bitsandbytes") is not None

from transformers.deepspeed import deepspeed_init, is_deepspeed_zero3_enabled
VALID_ROUTE_MODES = ("A", "B", "C")
ROUTE_SPEC_VERSION = "adsr_v1_20261214"


def _is_strict_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_sha256_hex(val) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


@dataclass
class MMOELoraConfigS(LoraConfig):
    """共享门控 MMoELoRA 配置类（TaCoMoE 实际使用的配置，peft_type 为 MMOELORAS）。"""
    task_num: int = field(default=2, metadata={"help": "The number of tasks."})
    task_embedding_dim: int = field(default=64)
    expert_num: int = field(default=4)
    route_mode: str = field(default="A", metadata={"help": "Routing mode: A (task-only), B (task+current), C (task+current+parent)."})
    router_input_dim: int = field(default=0, metadata={"help": "Frozen input embedding hidden size H (resolved from base model when 0 on new init)."})
    router_proj_dim: int = field(default=32, metadata={"help": "Shared semantic projection and MLP hidden dimension."})
    route_spec_version: str = field(default=ROUTE_SPEC_VERSION, metadata={"help": "Frozen Phase-1 routing specification version."})
    weights_sha256: Optional[str] = field(default=None, metadata={"help": "Raw SHA-256 hex digest of paired adapter_model.bin."})

    def __post_init__(self):
        if self.peft_type not in (None, PeftType.MMOELORAS, "MMOELORAS"):
            raise ValueError(f"MMOELoraConfigS requires peft_type='MMOELORAS', got {self.peft_type!r}.")
        self.peft_type = PeftType.MMOELORAS
        self.validate_mmoelora_fields()

    def validate_mmoelora_fields(self):
        if self.peft_type not in (PeftType.MMOELORAS, "MMOELORAS"):
            raise ValueError(f"MMOELoraConfigS peft_type corrupted to {self.peft_type!r}.")
        if self.task_type is not None and self.task_type != "CAUSAL_LMS" and getattr(self.task_type, "value", self.task_type) != "CAUSAL_LMS":
            raise ValueError(
                f"MMOELoraConfigS requires task_type='CAUSAL_LMS', got {self.task_type!r}."
            )
        if not isinstance(self.route_mode, str) or self.route_mode not in VALID_ROUTE_MODES:
            raise ValueError(f"Invalid route_mode={self.route_mode!r}; expected one of {VALID_ROUTE_MODES}.")
        if not _is_strict_int(self.router_proj_dim) or self.router_proj_dim <= 0:
            raise ValueError(f"router_proj_dim must be a positive int (not bool), got {self.router_proj_dim!r}.")
        if not _is_strict_int(self.router_input_dim) or self.router_input_dim < 0:
            raise ValueError(f"router_input_dim must be an int >= 0 (not bool), got {self.router_input_dim!r}.")
        if not _is_strict_int(self.task_num) or self.task_num <= 0:
            raise ValueError(f"task_num must be a positive int (not bool), got {self.task_num!r}.")
        if not _is_strict_int(self.task_embedding_dim) or self.task_embedding_dim <= 0:
            raise ValueError(f"task_embedding_dim must be a positive int (not bool), got {self.task_embedding_dim!r}.")
        if not _is_strict_int(self.expert_num) or self.expert_num <= 0:
            raise ValueError(f"expert_num must be a positive int (not bool), got {self.expert_num!r}.")
        if not isinstance(self.route_spec_version, str) or self.route_spec_version != ROUTE_SPEC_VERSION:
            raise ValueError(
                f"Unsupported route_spec_version={self.route_spec_version!r}; expected {ROUTE_SPEC_VERSION!r}."
            )
        if self.weights_sha256 is not None and not _is_sha256_hex(self.weights_sha256):
            raise ValueError(
                f"weights_sha256 must be a 64-character lowercase hex digest or None, got {self.weights_sha256!r}."
            )



class MMOELoraModelS(MMOELoraModel):
    """将底座模型的目标线性层替换为 MMOELoraLinearS 的模型封装类。"""

    def __init__(self, model, config, adapter_name):

        super().__init__(model, config, adapter_name)
        print('====loading MMOELoraModelS=====')



    def _find_and_replace(self, adapter_name):
        """遍历底座模型子模块，将匹配 target_modules 的 Linear/Conv1D 替换为 MMOELoraLinearS。"""
        lora_config = self.peft_config[adapter_name]
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)
        if loaded_in_8bit and not is_bnb_available():
            raise ImportError(
                "To use Lora with 8-bit quantization, please install the `bitsandbytes` package. "
                "You can install it with `pip install bitsandbytes`."
            )
        is_target_modules_in_base_model = False
        # ChatGLM 内部隐状态布局为 (seq_len, batch, dim)，而 Qwen2 等模型为 (batch, seq_len, dim)
        batch_first = getattr(getattr(self.model, "config", None), "model_type", "") != "chatglm"
        kwargs = {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout,
            "fan_in_fan_out": lora_config.fan_in_fan_out,
            "init_lora_weights": lora_config.init_lora_weights,
            "task_num": lora_config.task_num,
            "task_embedding_dim": lora_config.task_embedding_dim,
            "expert_num": lora_config.expert_num,
            "batch_first": batch_first,
        }
        key_list = [key for key, _ in self.model.named_modules()]   # all module in raw model
        for key in key_list:
            # find the corresponding modules. target module has been split into list.
            if isinstance(lora_config.target_modules, str):
                target_module_found = re.fullmatch(lora_config.target_modules, key)
            else:
                target_module_found = any(key.endswith(target_key) for target_key in lora_config.target_modules)
            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = _get_submodules(self.model, key)
                bias = target.bias is not None
                if isinstance(target, MMOELoraLayer):
                    target.update_layer(
                        adapter_name,
                        lora_config.init_r,
                        lora_config.lora_alpha,
                        lora_config.lora_dropout,
                        lora_config.init_lora_weights,
                    )
                else:
                    if loaded_in_8bit and isinstance(target, bnb.nn.Linear8bitLt):
                        raise NotImplementedError
                    else:
                        if isinstance(target, torch.nn.Linear):
                            in_features, out_features = target.in_features, target.out_features
                            if kwargs["fan_in_fan_out"]:
                                warnings.warn(
                                    "fan_in_fan_out is set to True but the target module is `torch.nn.Linear`. "
                                    "Setting fan_in_fan_out to False."
                                )
                                kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = False
                        elif isinstance(target, Conv1D):
                            in_features, out_features = (
                                target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
                            )
                            if not kwargs["fan_in_fan_out"]:
                                warnings.warn(
                                    "fan_in_fan_out is set to False but the target module is `Conv1D`. "
                                    "Setting fan_in_fan_out to True."
                                )
                                kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = True
                        else:
                            raise ValueError(
                                f"Target module {target} is not supported. "
                                f"Currently, only `torch.nn.Linear` and `Conv1D` are supported."
                            )
                        new_module = MMOELoraLinearS(adapter_name, in_features, out_features, 
                                                    bias=bias, **kwargs)

                    self._replace_module(parent, target_name, new_module, target)
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {lora_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )


def NCELoss(A_out, expert, temperature):
    """
    专家表示对比损失（InfoNCE 早期实现，当前主流程已在 Trainer 中计算对比损失）。

    Args:
        A_out: 各专家降维后的特征张量，形状 (seq_len, batch_size, expert_num, dim)
        expert: 专家路由权重，形状 (batch_size, expert_num)
        temperature: 温度系数（函数内固定为 0.07）
    """
    temperature = 0.07
    # 扩展路由权重维度并与专家平均响应相乘，筛选被激活的专家位置
    expert = expert.unsqueeze(0).unsqueeze(-1)
    Gate = A_out.mean(dim=-1, keepdim=True) * expert

    seq_len, batch_size, n, dim = A_out.shape
    experts_select = (Gate > 1e-4).bool()
    # 对专家特征做 L2 归一化，以便内积直接等价于余弦相似度
    A_out = A_out / A_out.norm(dim=-1, keepdim=True)
    experts_select = experts_select.permute(2, 1, 0, 3).reshape(n, batch_size * seq_len)
    # 构造同专家激活的正样本对掩码
    p_mask = experts_select.unsqueeze(2) * experts_select.unsqueeze(1)

    A_out = A_out.permute(2, 1, 0, 3).reshape(n, batch_size * seq_len, dim)
    mask = ~torch.eye(batch_size * seq_len, dtype=bool, device=A_out.device)
    product = torch.matmul(A_out, A_out.transpose(1, 2))
    clip_value = 10.0

    # 计算截断后的指数相似度并归一化得到 InfoNCE 负对数似然损失
    product = torch.exp((product / temperature).clamp(-clip_value, clip_value)) * p_mask.float()
    denominator = product.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    p_product = (product / denominator).clamp(min=1e-8, max=1e8)

    loss = -torch.log(p_product)
    return loss.mean()


class MMOELoraLinearS(MMOELoraLinear):
    """共享门控的多专家 LoRA 线性层：向量化计算所有专家输出，并返回专家隐表示 E 供对比学习使用。"""

    def __init__(self, 
                 adapter_name: str, 
                 in_features: int, 
                 out_features: int, 
                 r: int = 0, 
                 lora_alpha: int = 1, 
                 lora_dropout: float = 0, 
                 fan_in_fan_out: bool = False, 
                 **kwargs):
        self.batch_first = kwargs.pop("batch_first", False)
        super().__init__(adapter_name, in_features, out_features, r, lora_alpha, lora_dropout, fan_in_fan_out, **kwargs)


    def unmerge(self, expert_weight):
        """按给定的共享路由权重 expert_weight 撤销已合并到主干权重的专家增量。"""
        if self.active_adapter not in self.lora_A.keys():
            return
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            for i in range(self.expert_num):
                lora_A_weights = self.lora_A[self.active_adapter].loraA[i].mlp.weight
                lora_B_weights = self.lora_B[self.active_adapter].loraB[i].mlp.weight
                self.weight.data -= (
                    transpose(
                        lora_B_weights @ lora_A_weights,
                        self.fan_in_fan_out,
                    )
                    * self.scaling[self.active_adapter]
                    * expert_weight[..., i]
                )
            self.merged = False


    def forward(self, x: torch.Tensor, **kwargs):
        """
        前向传播。

        Args:
            x: 输入特征，ChatGLM 为 (seq_len, batch_size, in_features)，Qwen2 为 (batch_size, seq_len, in_features)
            kwargs["task_id"]: 实为外层共享门控算出的专家路由权重 expert_weight，形状 (batch_size, expert_num)

        Returns:
            result: 融合主干与多专家 LoRA 增量后的输出张量
            expert_weight: 透传的专家路由权重
            E: 各专家降维后的隐表示，统一整理为 (seq_len, batch_size, expert_num, r_e)，供对比损失使用
        """
        expert_weight = kwargs.get("task_id", None)
        previous_dtype = x.dtype
        E = None

        if self.active_adapter not in self.lora_A.keys():
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            return result, expert_weight, E
        if self.disable_adapters:
            if self.r[self.active_adapter] > 0 and self.merged:
                self.unmerge(expert_weight)
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.r[self.active_adapter] > 0 and not self.merged:
            # 1. 计算冻结主干线性层输出
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            x_lora = x.to(self.lora_A[self.active_adapter].loraA[0].weight.dtype)
            x_drop = self.lora_dropout[self.active_adapter](x_lora)

            # 2. 将所有专家的 A 权重按行拼接、B 权重按列拼接，单次矩阵乘完成多专家投影
            ad = self.active_adapter
            A_cat = torch.cat([self.lora_A[ad].loraA[i].mlp.weight for i in range(self.expert_num)], dim=0)
            B_cat = torch.cat([self.lora_B[ad].loraB[i].mlp.weight for i in range(self.expert_num)], dim=1)
            a_all = F.linear(x_drop, A_cat)
            r_e = a_all.size(-1) // self.expert_num  # 单个专家的低秩维度

            # 3. 拆分专家维度、按共享路由权重加权，并保存统一布局的专家隐表示 E
            if self.batch_first:
                batch_size, seq_len, _ = x.size()
                a_exp = a_all.view(batch_size, seq_len, self.expert_num, r_e)
                E = a_exp.permute(1, 0, 2, 3).contiguous()  # 统一转为 (seq_len, batch_size, expert_num, r_e)
                w = expert_weight.to(a_exp.dtype).view(batch_size, 1, self.expert_num, 1)
                a_weighted = (a_exp * w).reshape(batch_size, seq_len, self.expert_num * r_e)
            else:
                seq_len, batch_size, _ = x.size()
                a_exp = a_all.view(seq_len, batch_size, self.expert_num, r_e)
                E = a_exp
                w = expert_weight.to(a_exp.dtype).view(1, batch_size, self.expert_num, 1)
                a_weighted = (a_exp * w).reshape(seq_len, batch_size, self.expert_num * r_e)

            # 4. 经拼接后的 B_cat 升维并乘以 scaling 后叠加到主干输出
            lora_out = F.linear(a_weighted, B_cat) * self.scaling[ad]
            result = result + lora_out.to(result.dtype)
        else:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        result = result.to(previous_dtype)
        return result, expert_weight, E
