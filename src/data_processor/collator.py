# -*- encoding: utf-8 -*-
"""
动态批处理整理器（Data Collator）。

在每个 batch 内按当前 batch 的最长序列进行动态 padding，减少无效填充计算；
同时在多任务路由模式下先分离出 task_id 与 reply_meta，待序列填充完成后按原样本顺序显式堆叠，
防止 tokenizer.pad 将元数据误当作变长 token 序列填充。
"""
from dataclasses import dataclass
from typing import Any, Dict, Sequence
import torch
import transformers
from transformers import DataCollatorForSeq2Seq

# PyTorch 交叉熵损失默认忽略的标签值
IGNORE_INDEX = -100


def _parse_strict_int(val: Any, field_name: str, idx: int) -> int:
    if isinstance(val, torch.Tensor):
        if val.numel() != 1 or val.dtype == torch.bool or torch.is_floating_point(val) or torch.is_complex(val):
            raise ValueError(f"Invalid tensor for {field_name} at index {idx}: shape={tuple(val.shape)}, dtype={val.dtype}.")
        return int(val.item())
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_name} at index {idx} must be an integer (not bool), got {val!r} ({type(val).__name__}).")
    return int(val)


def _stack_reply_meta(meta_items: Sequence[Any]) -> torch.Tensor:
    rows = []
    for idx, item in enumerate(meta_items):
        if isinstance(item, torch.Tensor):
            if item.dtype == torch.bool or torch.is_floating_point(item) or torch.is_complex(item):
                raise ValueError(f"reply_meta tensor at index {idx} must be integer (not bool/float), got {item.dtype}.")
            t = item.detach().to(dtype=torch.long, device="cpu")
        elif isinstance(item, (list, tuple)):
            vals = [_parse_strict_int(x, "reply_meta_elem", idx) for x in item]
            t = torch.tensor(vals, dtype=torch.long)
        else:
            raise ValueError(f"Unsupported reply_meta item type at index {idx}: {type(item).__name__}.")
        if t.shape != (5,):
            raise ValueError(f"Expected reply_meta item shape (5,) at index {idx}, got {tuple(t.shape)}.")
        us, ue, ps, pe, l_prompt = t.tolist()
        if l_prompt <= 0:
            raise ValueError(f"Invalid L_prompt={l_prompt} in reply_meta at index {idx}.")
        for span_name, s, e in (("current", us, ue), ("parent", ps, pe)):
            if s == -1 or e == -1:
                if not (s == -1 and e == -1):
                    raise ValueError(f"Malformed sentinel for {span_name} span [{s}, {e}) at index {idx}.")
            elif not (0 <= s < e <= l_prompt):
                raise ValueError(f"Out-of-bounds {span_name} span [{s}, {e}) for L_prompt={l_prompt} at index {idx}.")
        if us >= 0 and ps >= 0 and pe > us:
            raise ValueError(
                f"Overlapping or inverted parent/current spans in collator at index {idx}: "
                f"parent=[{ps}, {pe}), current=[{us}, {ue})."
            )
        rows.append(t)
    return torch.stack(rows, dim=0)


@dataclass
class LongestSequenceCollator(object):
    """监督微调（SFT）动态右填充整理器，将变长样本列表打包为可直接送入模型的张量字典。"""

    tokenizer: transformers.PreTrainedTokenizer
    task_flag: bool    # 是否包含多任务 ID（用于 MoE 任务路由）
    depart_flag: bool  # 是否包含额外的科室/实体特征（历史遗留多任务扩展字段）
    require_reply_meta: bool = False  # Qwen 多任务路径下强制校验并堆叠 reply_meta

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        if not instances:
            raise ValueError("LongestSequenceCollator received an empty batch.")
        # 1. 先分离序列字段与路由元数据，并在右填充前校验提示长度与监督答案边界
        raw_input_ids = []
        raw_labels = []
        for idx, inst in enumerate(instances):
            inp = inst["input_ids"] if isinstance(inst["input_ids"], torch.Tensor) else torch.tensor(inst["input_ids"], dtype=torch.long)
            lbl = inst["labels"] if isinstance(inst["labels"], torch.Tensor) else torch.tensor(inst["labels"], dtype=torch.long)
            if inp.dim() != 1 or lbl.dim() != 1 or inp.shape[0] != lbl.shape[0]:
                raise ValueError(
                    f"Mismatched 1D input_ids/labels at train collator index {idx}: "
                    f"{tuple(inp.shape)} vs {tuple(lbl.shape)}."
                )
            if inp.dtype == torch.bool or lbl.dtype == torch.bool or torch.is_floating_point(inp) or torch.is_floating_point(lbl):
                raise ValueError(f"Non-integer input_ids/labels at train collator index {idx}.")
            raw_input_ids.append(inp.to(dtype=torch.long))
            raw_labels.append(lbl.to(dtype=torch.long))

        has_meta = [("reply_meta" in inst) for inst in instances]
        if self.require_reply_meta and not all(has_meta):
            raise ValueError("Missing reply_meta column in LongestSequenceCollator when require_reply_meta=True.")
        if any(has_meta) and not all(has_meta):
            raise ValueError("Inconsistent presence of reply_meta across instances in batch.")
        meta_tensor = _stack_reply_meta([inst["reply_meta"] for inst in instances]) if all(has_meta) else None

        task_id_vals = None
        if self.task_flag:
            if not all("task_id" in inst for inst in instances):
                raise ValueError("Missing task_id column in LongestSequenceCollator when task_flag=True.")
            task_id_vals = [_parse_strict_int(inst["task_id"], "task_id", idx) for idx, inst in enumerate(instances)]
            if any(t < 1 for t in task_id_vals):
                raise ValueError(f"Invalid non-positive task_id in LongestSequenceCollator: {task_id_vals}.")

        if meta_tensor is not None:
            for idx in range(len(instances)):
                us, ue, ps, pe, l_prompt = meta_tensor[idx].tolist()
                seq_len = int(raw_input_ids[idx].shape[0])
                lbl_i = raw_labels[idx]
                if l_prompt >= seq_len:
                    raise ValueError(
                        f"Training instance {idx} has L_prompt={l_prompt} >= full sequence length {seq_len} (no supervised target tokens)."
                    )
                if not bool((lbl_i[:l_prompt] == IGNORE_INDEX).all()):
                    raise ValueError(
                        f"Prompt/answer boundary violation in LongestSequenceCollator at index {idx}: "
                        f"supervised token found inside prompt prefix [0, {l_prompt})."
                    )
                if int(lbl_i[l_prompt].item()) == IGNORE_INDEX:
                    raise ValueError(
                        f"Prompt/answer boundary violation in LongestSequenceCollator at index {idx}: "
                        f"labels[{l_prompt}] == {IGNORE_INDEX} instead of first supervised answer token."
                    )
                if task_id_vals is not None and task_id_vals[idx] == 1:
                    if [us, ue, ps, pe] != [-1, -1, -1, -1]:
                        raise ValueError(
                            f"Leakage guard in LongestSequenceCollator at index {idx}: "
                            f"reply task (ID 1) must carry [-1,-1,-1,-1] spans, got [{us},{ue},{ps},{pe}]."
                        )

        input_ids = torch.nn.utils.rnn.pad_sequence(
            raw_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(raw_labels, batch_first=True, padding_value=IGNORE_INDEX)

        out: Dict[str, torch.Tensor] = dict(
            input_ids=input_ids,
            labels=labels,
        )

        if self.task_flag:
            out["task_id"] = torch.tensor(task_id_vals, dtype=torch.long)

            if meta_tensor is not None:
                out["reply_meta"] = meta_tensor

            if self.depart_flag:
                depart = [_parse_strict_int(inst["depart"], "depart", idx) for idx, inst in enumerate(instances)]
                out["depart"] = torch.tensor(depart, dtype=torch.long)
                entity = [
                    inst["entity"] if isinstance(inst["entity"], torch.Tensor) else torch.tensor(inst["entity"], dtype=torch.long)
                    for inst in instances
                ]
                out["entity"] = torch.stack(entity, dim=0).long()

        return out


class EvalSeq2SeqCollator(object):
    """
    评估/预测阶段左填充整理器：
    先将 task_id 与 reply_meta 从样本字典中剥离，交由 DataCollatorForSeq2Seq 执行单次左填充，
    随后按原始批次顺序精确堆叠回批次字典，彻底避免 tokenizer.pad 误触元数据。
    """

    def __init__(
        self,
        tokenizer: transformers.PreTrainedTokenizer,
        model: Any = None,
        label_pad_token_id: int = IGNORE_INDEX,
        pad_to_multiple_of: Any = None,
        padding: bool = True,
        task_flag: bool = False,
        require_reply_meta: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.task_flag = task_flag
        self.require_reply_meta = require_reply_meta
        self.base_collator = DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
            label_pad_token_id=label_pad_token_id,
            pad_to_multiple_of=pad_to_multiple_of,
            padding=padding,
        )

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        if self.padding_required:
            self.tokenizer.padding_side = "left"

        stripped = []
        task_ids = []
        reply_metas = []
        has_meta = [("reply_meta" in inst) for inst in instances]
        if self.require_reply_meta and not all(has_meta):
            raise ValueError("Missing reply_meta column in EvalSeq2SeqCollator when require_reply_meta=True.")
        if any(has_meta) and not all(has_meta):
            raise ValueError("Inconsistent presence of reply_meta across eval batch instances.")

        if not instances:
            raise ValueError("EvalSeq2SeqCollator received an empty batch.")
        for idx, inst in enumerate(instances):
            item = {}
            for k, v in inst.items():
                if k in ("task_id", "reply_meta"):
                    continue
                # DataCollatorForSeq2Seq 对 Python list 处理最稳定，若 set_format('torch') 传入 Tensor 统一转 list
                item[k] = v.tolist() if isinstance(v, torch.Tensor) else v
            stripped.append(item)
            if self.task_flag:
                if "task_id" not in inst:
                    raise ValueError("Missing task_id column in EvalSeq2SeqCollator when task_flag=True.")
                tid = _parse_strict_int(inst["task_id"], "task_id", idx)
                if tid < 1:
                    raise ValueError(f"Invalid non-positive task_id={tid} at eval collator index {idx}.")
                task_ids.append(tid)
            if all(has_meta):
                reply_metas.append(inst["reply_meta"])

        meta_tensor = None
        if reply_metas:
            meta_tensor = _stack_reply_meta(reply_metas)
            for idx in range(len(instances)):
                us, ue, ps, pe, l_prompt = meta_tensor[idx].tolist()
                unpadded_len = len(stripped[idx]["input_ids"])
                if unpadded_len != l_prompt:
                    raise ValueError(
                        f"Eval instance {idx} unpadded input_ids length {unpadded_len} != L_prompt {l_prompt}."
                    )
                if self.task_flag and task_ids[idx] == 1 and [us, ue, ps, pe] != [-1, -1, -1, -1]:
                    raise ValueError(
                        f"Leakage guard in EvalSeq2SeqCollator at index {idx}: "
                        f"reply task (ID 1) must carry [-1,-1,-1,-1] spans, got [{us},{ue},{ps},{pe}]."
                    )

        batch = self.base_collator(stripped)
        if self.task_flag:
            batch["task_id"] = torch.tensor(task_ids, dtype=torch.long)
        if meta_tensor is not None:
            batch["reply_meta"] = meta_tensor
        return batch

    @property
    def padding_required(self) -> bool:
        return bool(self.base_collator.padding)
