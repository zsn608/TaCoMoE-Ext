# -*- encoding: utf-8 -*-
"""
共享门控网络（Shared Gate）模块。

用于在 PeftModelForCausalLMShared 顶层将任务嵌入（task_em）及可选的回复感知话语语义特征
映射为各专家的权重分布，避免在每一个 Transformer 层中重复维护独立的门控参数。

第一阶段冻结规格（adsr_v1_20261214）：
  - A 组：alpha = softmax(GateL(t))（原任务门控，0 新增参数）
  - B 组：z = [t, U, 0, 0]（当前句有效时），不读取父句词向量
  - C 组：z = [t, U, V - U, 1]（当前句与直接父句均完整有效时；否则退化为 B 公式）
  - 各组 reply（task_id == 1）或当前句不可用：跳过残差直接走原任务门控
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import PeftConfig

VALID_ROUTE_MODES = ("A", "B", "C")
REPLY_TASK_ID = 1


class Gate(nn.Module):
    """基于 PeftConfig 初始化的顶层共享门控（支持 A / B / C 三种路由模式）。"""

    def __init__(self, peft_config: PeftConfig, adapter_name="default"):
        super().__init__()

        self.expert_num = int(peft_config.expert_num)
        self.task_num = int(peft_config.task_num)
        self.te_dim = int(peft_config.task_embedding_dim)
        self.route_mode = getattr(peft_config, "route_mode", "A")
        if self.route_mode not in VALID_ROUTE_MODES:
            raise ValueError(f"Unsupported route_mode={self.route_mode!r}; expected one of {VALID_ROUTE_MODES}.")

        # 原版任务线性门控（A / B / C 共有，消费相同的全局 RNG 状态）
        self.GateL = nn.Linear(self.te_dim, self.expert_num, bias=False)
        self.act = nn.Softmax(dim=1)

        if self.route_mode in ("B", "C"):
            self.in_dim = int(getattr(peft_config, "router_input_dim", 0))
            self.proj_dim = int(getattr(peft_config, "router_proj_dim", 32))
            if self.in_dim <= 0:
                raise ValueError(
                    f"Dynamic route_mode={self.route_mode!r} requires positive router_input_dim, got {self.in_dim}."
                )
            if self.proj_dim != 32:
                raise ValueError(
                    f"Frozen Phase-1 spec fixes router_proj_dim=32, got {self.proj_dim}."
                )
            # 使用隔离的随机数流初始化新增模块：
            # 1) B 与 C 从相同随机种子出发时，sem_proj / fc1 / fc2 初值逐位相等；
            # 2) 退出后恢复全局 CPU/CUDA RNG 状态，确保 A/B/C 后续数据采样与 Dropout 随机流完全一致。
            cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=cuda_devices):
                self.sem_proj = nn.Linear(self.in_dim, self.proj_dim, bias=False)
                self.fc1 = nn.Linear(self.te_dim + 2 * self.proj_dim + 1, self.proj_dim, bias=False)
                self.fc2 = nn.Linear(self.proj_dim, self.expert_num, bias=False)
                nn.init.normal_(self.fc2.weight, mean=0.0, std=0.001)

    @staticmethod
    def _validate_and_shift_spans(
        route_mode: str,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        reply_meta: torch.Tensor,
        is_reply_task: torch.Tensor,
        has_labels: bool,
        labels: torch.Tensor = None,
    ):
        """
        逐样本校验 reply_meta = [us, ue, ps, pe, L_prompt] 的哨兵合法性、父子不重叠、提示/答案边界与左右填充偏移。
        任何缺列、越界、半截哨兵、父子跨度重叠、提示越入答案区或填充掩码错位均立即抛出 ValueError，绝不静默降级。
        """
        if input_ids is None or not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
            raise ValueError("Gate requires 2D input_ids tensor when validating or computing reply_meta routing.")
        if input_ids.dtype == torch.bool or torch.is_floating_point(input_ids) or torch.is_complex(input_ids):
            raise ValueError(f"input_ids must be integer tensor, got {input_ids.dtype}.")
        if reply_meta is None or not isinstance(reply_meta, torch.Tensor):
            raise ValueError("Missing reply_meta tensor.")
        if reply_meta.dim() != 2 or reply_meta.shape[1] != 5:
            raise ValueError(f"Expected reply_meta shape (batch, 5), got {tuple(reply_meta.shape)}.")
        if reply_meta.dtype == torch.bool or reply_meta.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"reply_meta must be int32/int64 tensor (not bool), got {reply_meta.dtype}.")

        bs, width = input_ids.shape
        if reply_meta.shape[0] != bs:
            raise ValueError(f"Batch size mismatch: input_ids={bs} vs reply_meta={reply_meta.shape[0]}.")
        if is_reply_task is None or not isinstance(is_reply_task, torch.Tensor) or is_reply_task.shape != (bs,):
            raise ValueError("is_reply_task boolean mask of shape (batch,) is required.")
        if is_reply_task.dtype != torch.bool:
            raise ValueError(f"is_reply_task must have torch.bool dtype, got {is_reply_task.dtype}.")
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != input_ids.shape:
                raise ValueError(
                    f"attention_mask shape {tuple(getattr(attention_mask, 'shape', ())) } != input_ids shape {tuple(input_ids.shape)}."
                )

        first_sup_cpu = None
        if labels is not None:
            if not isinstance(labels, torch.Tensor) or labels.shape != input_ids.shape:
                raise ValueError(
                    f"labels shape {tuple(getattr(labels, 'shape', ()))} != input_ids shape {tuple(input_ids.shape)}."
                )
            if labels.dtype == torch.bool or torch.is_floating_point(labels) or torch.is_complex(labels):
                raise ValueError(f"labels must be integer tensor, got {labels.dtype}.")
            # 仅用于防泄漏边界断言（绝不读取任何答案数值参与路由特征）：
            # 利用结合律 min 归约在设备端定位每行首个 labels != -100 的列索引
            sup_mask = (labels != -100)
            col_grid = torch.arange(width, device=labels.device, dtype=torch.int64).unsqueeze(0)
            first_sup_cpu = torch.where(
                sup_mask, col_grid, torch.full((1, 1), width, device=labels.device, dtype=torch.int64)
            ).min(dim=1).values.detach().to("cpu").tolist()

        meta_cpu = reply_meta.detach().to("cpu", dtype=torch.int64).tolist()
        reply_flags = is_reply_task.detach().to("cpu").tolist()
        mask_cpu = attention_mask.detach().to("cpu") if attention_mask is not None else None

        plan = []
        for b in range(bs):
            us, ue, ps, pe, l_prompt = meta_cpu[b]
            if l_prompt <= 0 or l_prompt > width:
                raise ValueError(
                    f"Invalid L_prompt={l_prompt} at batch row {b} for sequence width={width}."
                )

            if first_sup_cpu is not None:
                fs = first_sup_cpu[b]
                if fs >= width:
                    raise ValueError(
                        f"Training row {b} contains zero supervised target tokens (all labels == -100)."
                    )
                if fs != l_prompt:
                    raise ValueError(
                        f"Prompt/answer boundary violation at row {b}: first supervised label index {fs} "
                        f"!= L_prompt {l_prompt} (anti-leakage guard)."
                    )

            # 1) 先在未平移坐标系检查哨兵 [-1, -1]、合法半开区间 [0, L_prompt) 及父子不重叠 pe <= us
            for span_name, s, e in (("current", us, ue), ("parent", ps, pe)):
                if s == -1 or e == -1:
                    if not (s == -1 and e == -1):
                        raise ValueError(
                            f"Malformed sentinel for {span_name} span [{s}, {e}) at row {b}; expected [-1, -1]."
                        )
                else:
                    if not (0 <= s < e <= l_prompt):
                        raise ValueError(
                            f"Out-of-bounds {span_name} span [{s}, {e}) for L_prompt={l_prompt} at row {b}."
                        )
            if us >= 0 and ps >= 0 and pe > us:
                raise ValueError(
                    f"Overlapping or inverted parent/current spans at row {b}: parent=[{ps}, {pe}), current=[{us}, {ue})."
                )

            # 2) 计算并校验左右填充偏移 shift
            if has_labels:
                # 训练右填充路径：提示词位于序列最左侧 [0, L_prompt)
                if mask_cpu is not None:
                    nz = mask_cpu[b] != 0
                    if int(nz.sum().item()) < l_prompt or not bool(nz[:l_prompt].all()):
                        raise ValueError(
                            f"Training attention_mask does not cover right-padded prompt [0, {l_prompt}) at row {b}."
                        )
                shift = 0
            else:
                # 推理/生成纯提示路径：单次左填充，shift 必须等于首个非 0 mask 位置且等于 width - L_prompt
                if mask_cpu is not None:
                    nz = mask_cpu[b] != 0
                    valid_cnt = int(nz.sum().item())
                    if valid_cnt != l_prompt:
                        raise ValueError(
                            f"Eval attention_mask valid token count {valid_cnt} != L_prompt {l_prompt} at row {b}."
                        )
                    first_one = int(nz.nonzero(as_tuple=False)[0].item())
                    expected_shift = width - l_prompt
                    if first_one != expected_shift or not bool(nz[first_one:].all()):
                        raise ValueError(
                            f"Non-contiguous left-padding mask at row {b}: first_one={first_one}, expected={expected_shift}."
                        )
                    shift = first_one
                else:
                    if width != l_prompt:
                        raise ValueError(
                            f"Missing attention_mask for padded eval sequence (width={width}, L_prompt={l_prompt}) at row {b}."
                        )
                    shift = 0

            # 3) 按任务与有效跨度分流
            if reply_flags[b]:
                if not (us == -1 and ue == -1 and ps == -1 and pe == -1):
                    raise ValueError(
                        f"Leakage guard triggered at row {b}: reply task (ID 1) must have [-1,-1,-1,-1] spans, got [{us},{ue},{ps},{pe}]."
                    )
                plan.append((False, None, False, None))
                continue

            if us == -1:
                # 当前句不可用（如超长被左截断或空跨度回退）：跳过残差走原任务门控
                plan.append((False, None, False, None))
                continue

            cs, ce = us + shift, ue + shift
            if not (0 <= cs < ce <= shift + l_prompt <= width):
                raise ValueError(f"Shifted current span [{cs}, {ce}) out of valid prompt range at row {b}.")

            if route_mode == "C" and ps >= 0:
                p_s, p_e = ps + shift, pe + shift
                if not (0 <= p_s < p_e <= shift + l_prompt <= width):
                    raise ValueError(f"Shifted parent span [{p_s}, {p_e}) out of valid prompt range at row {b}.")
                plan.append((True, (cs, ce), True, (p_s, p_e)))
            else:
                # B 组（不读取父句）或 C 组无有效父句（根句/父句被截断）：走 B 公式 z=[t, U, 0, 0]
                plan.append((True, (cs, ce), False, None))

        return plan

    def forward(
        self,
        task_em: torch.Tensor,
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        reply_meta: torch.Tensor = None,
        embed_weight: torch.Tensor = None,
        is_reply_task: torch.Tensor = None,
        has_labels: bool = False,
        labels: torch.Tensor = None,
    ) -> torch.Tensor:
        if labels is not None:
            has_labels = True
        if self.route_mode == "A":
            # A 组若携带了 reply_meta，同样执行边界与格式校验以便尽早暴露接线错误，但输出严格走原计算路径
            if reply_meta is not None:
                self._validate_and_shift_spans(
                    "A", input_ids, attention_mask, reply_meta, is_reply_task, has_labels, labels=labels
                )
            y = self.GateL(task_em)
            y = self.act(y)
            return y

        # B / C 动态路由模式：严禁缺失任何元数据或词表权重
        if reply_meta is None or input_ids is None or embed_weight is None or is_reply_task is None:
            raise ValueError(
                f"Dynamic route_mode={self.route_mode!r} requires input_ids, reply_meta, embed_weight, and is_reply_task."
            )
        if embed_weight.dim() != 2 or embed_weight.shape[1] != self.in_dim:
            raise ValueError(
                f"Embedding weight shape {tuple(embed_weight.shape)} incompatible with router_input_dim={self.in_dim}."
            )

        plan = self._validate_and_shift_spans(
            self.route_mode, input_ids, attention_mask, reply_meta, is_reply_task, has_labels, labels=labels
        )

        bs = task_em.shape[0]
        device = task_em.device

        active_rows = [idx for idx, item in enumerate(plan) if item[0]]
        fallback_rows = [idx for idx, item in enumerate(plan) if not item[0]]

        # 全部样本回退（如整批均为 reply 任务）时，直接按原任务门控计算
        if not active_rows:
            y = self.act(self.GateL(task_em))
            if self.training:
                # 保证 DeepSpeed/DDP 全 reply 微批反传时动态参数图连通（零梯度而非未参与图异常），不改变任何数值
                zero_touch = 0.0 * (
                    self.sem_proj.weight.float().sum()
                    + self.fc1.weight.float().sum()
                    + self.fc2.weight.float().sum()
                )
                y = y + zero_touch.to(y.dtype)
            return y

        # 1) 在 no_grad 下使用 F.embedding 只读取有效正文 token 行并在 FP32 求均值，避开 enable_input_require_grads 钩子
        mean_u_list = []
        mean_v_list = []
        parent_sub_indices = []
        m_vals = []

        with torch.no_grad():
            for sub_idx, b in enumerate(active_rows):
                _, (cs, ce), use_par, par_slice = plan[b]
                u_ids = input_ids[b, cs:ce]
                u_vec = F.embedding(u_ids, embed_weight).float().mean(dim=0)
                mean_u_list.append(u_vec)
                if use_par:
                    p_s, p_e = par_slice
                    p_ids = input_ids[b, p_s:p_e]
                    p_vec = F.embedding(p_ids, embed_weight).float().mean(dim=0)
                    mean_v_list.append(p_vec)
                    parent_sub_indices.append(sub_idx)
                    m_vals.append(1.0)
                else:
                    m_vals.append(0.0)

            mean_u = torch.stack(mean_u_list, dim=0).to(device=device, dtype=torch.float32)  # [n_act, H]
            m_col = torch.tensor(m_vals, device=device, dtype=torch.float32).unsqueeze(-1)   # [n_act, 1]
            mean_v = (
                torch.stack(mean_v_list, dim=0).to(device=device, dtype=torch.float32)
                if mean_v_list
                else None
            )

        # 原任务线性项保持在原始精度上下文计算；仅将新增动态分支（P、无仿射LN、差分、W1/W2残差与Softmax）置于 autocast(False) 的纯 FP32 中
        raw_base_logits_act = self.GateL(task_em[active_rows])
        amp_dev = "cuda" if task_em.is_cuda else "cpu"
        with torch.autocast(device_type=amp_dev, enabled=False):
            u_proj = F.linear(mean_u, self.sem_proj.weight.float())
            U = F.layer_norm(u_proj, (self.proj_dim,), weight=None, bias=None, eps=1e-5)  # [n_act, 32]

            d = torch.zeros_like(U)
            if mean_v is not None:
                v_proj = F.linear(mean_v, self.sem_proj.weight.float())
                V = F.layer_norm(v_proj, (self.proj_dim,), weight=None, bias=None, eps=1e-5)  # [n_par, 32]
                idx_t = torch.tensor(parent_sub_indices, device=device, dtype=torch.long)
                d = d.index_copy(0, idx_t, V - U.index_select(0, idx_t))

            t_act = task_em[active_rows].float()  # [n_act, 64]
            z = torch.cat([t_act, U, d, m_col], dim=-1)  # [n_act, 129]
            h1 = F.linear(z, self.fc1.weight.float())
            h1 = F.silu(F.layer_norm(h1, (self.proj_dim,), weight=None, bias=None, eps=1e-5))
            delta_act = F.linear(h1, self.fc2.weight.float())  # [n_act, 8]

            base_logits_act = raw_base_logits_act.float()
            alpha_act = F.softmax(base_logits_act + delta_act, dim=-1)  # FP32 [n_act, 8]

        if not fallback_rows:
            return alpha_act

        # 混合批次按行分流合并：回退行严格走原任务门控公式，活跃行走 FP32 残差 Softmax
        alpha_out = torch.empty((bs, self.expert_num), device=device, dtype=torch.float32)
        act_idx_t = torch.tensor(active_rows, device=device, dtype=torch.long)
        fb_idx_t = torch.tensor(fallback_rows, device=device, dtype=torch.long)
        alpha_fb = self.act(self.GateL(task_em[fallback_rows])).float()
        alpha_out = alpha_out.index_copy(0, act_idx_t, alpha_act)
        alpha_out = alpha_out.index_copy(0, fb_idx_t, alpha_fb)
        return alpha_out


class GateN(nn.Module):
    """直接按 expert_num 和 task_embedding_dim 构造的共享任务门控。"""

    def __init__(self, expert_num, task_embedding_dim):
        super().__init__()

        self.expert_num = expert_num
        self.te_dim = task_embedding_dim

        self.GateL = nn.Linear(self.te_dim, self.expert_num, bias=False)
        self.act = nn.Softmax(dim=1)

    def forward(self, task_em):
        y = self.GateL(task_em)
        y = self.act(y)
        return y
