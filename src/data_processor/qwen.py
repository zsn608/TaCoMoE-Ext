# -*- encoding: utf-8 -*-
"""
Qwen2 多任务训练与生成评估数据处理器（含第一阶段冻结规格 adsr_v1_20261214 的正文跨度提取与统一左截断）。
"""
from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import torch

_TASK_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "task_dataset.json"

_LANG_SPECS = {
    "en": {
        "ctx": "###Context:",
        "struct": "###Replying structure:",
        "inp": "###Input:",
        "ans": "###Answer:",
        "line_re": re.compile(r"^(<root>|<u\d+>)speaker\d+: "),
    },
    "zh": {
        "ctx": "###上下文：",
        "struct": "###回复结构：",
        "inp": "###输入语句：",
        "ans": "###你的回答：",
        "line_re": re.compile(r"^(<root>|<u\d+>)说话人\d+："),
    },
}

_REPLY_EDGE_RE = re.compile(r"\('(<root>|<u\d+>)' -> '(<root>|<u\d+>)'\)\[relation=\"reply\"\]")
_ENTITY_LIST_RE = re.compile(r"entity_list\s*=\s*\[([^\]]*)\]")
_ENTITY_TAG_RE = re.compile(r"'(<root>|<u\d+>)'")
_UTT_ID_TAG_RE = re.compile(r"^<u(\d+)>$")


def load_task_str2id() -> Dict[str, int]:
    p = _TASK_DATASET_PATH if _TASK_DATASET_PATH.is_file() else Path("data/task_dataset.json")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)["str2id"]


def _find_unique_line_marker(text: str, marker: str, sample_key: str) -> int:
    first = text.find(marker)
    if first == -1:
        raise ValueError(f"[{sample_key}] Missing required section marker {marker!r}.")
    if text.find(marker, first + 1) != -1:
        raise ValueError(f"[{sample_key}] Duplicate section marker {marker!r} in prompt.")
    return first


def parse_context_utterance_char_spans(
    raw_input: str,
    task_name: str,
    sample_key: str = "",
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]], str]:
    """
    从原始 input 文本的 ###Context: / ###上下文： 段中精确解析当前句与直接父句纯正文字符半开区间 [cs, ce)。
    返回 (curr_char_span_in_raw, parent_char_span_in_raw, lang)。
    - reply 任务（ID 1）直接分流返回 (None, None, lang)，绝不读取答案或外部回复图。
    - 严禁匹配指令、图代码、重复 Input 段或答案区。
    """
    has_en = "\n###Context:\n" in raw_input
    has_zh = "\n###上下文：\n" in raw_input
    if has_en == has_zh:
        raise ValueError(f"[{sample_key}] Ambiguous or missing Context header (en={has_en}, zh={has_zh}).")
    lang = "en" if has_en else "zh"
    spec = _LANG_SPECS[lang]

    if task_name == "reply":
        # reply 任务的回复图是待生成答案：确认不含结构段，直接返回空跨度
        if f"\n{spec['struct']}\n" in raw_input or f"\n{spec['inp']}\n" in raw_input:
            raise ValueError(f"[{sample_key}] Unexpected structure/input section inside reply task prompt.")
        if not raw_input.endswith(f"\n{spec['ans']}"):
            raise ValueError(f"[{sample_key}] reply prompt does not end with answer marker {spec['ans']!r}.")
        return None, None, lang

    m_ctx = f"\n{spec['ctx']}\n"
    m_str = f"\n{spec['struct']}\n"
    m_inp = f"\n{spec['inp']}\n"
    m_ans = f"\n{spec['ans']}"

    i_ctx = _find_unique_line_marker(raw_input, m_ctx, sample_key)
    i_str = _find_unique_line_marker(raw_input, m_str, sample_key)
    i_inp = _find_unique_line_marker(raw_input, m_inp, sample_key)
    if not raw_input.endswith(m_ans):
        raise ValueError(f"[{sample_key}] Prompt does not end with answer marker {spec['ans']!r}.")
    i_ans = len(raw_input) - len(m_ans)
    if raw_input.find(m_ans) != i_ans:
        raise ValueError(f"[{sample_key}] Duplicate answer marker {spec['ans']!r} in prompt.")
    if not (i_ctx < i_str < i_inp < i_ans):
        raise ValueError(f"[{sample_key}] Section headers out of order: {(i_ctx, i_str, i_inp, i_ans)}.")

    ctx_start = i_ctx + len(m_ctx)
    ctx_block = raw_input[ctx_start:i_str]
    str_block = raw_input[i_str + len(m_str) : i_inp]
    inp_line = raw_input[i_inp + len(m_inp) : i_ans]

    if "\n" in inp_line or not inp_line:
        raise ValueError(f"[{sample_key}] Expected single non-empty utterance line in Input section.")

    ctx_lines = ctx_block.split("\n")
    if not ctx_lines or any(not ln for ln in ctx_lines):
        raise ValueError(f"[{sample_key}] Empty line inside Context section.")

    # 输入句必须与上下文末行逐字一致
    if ctx_lines[-1] != inp_line:
        raise ValueError(
            f"[{sample_key}] Input line does not match last Context line: {inp_line!r} vs {ctx_lines[-1]!r}."
        )

    line_re = spec["line_re"]
    ctx_tags: List[str] = []
    ctx_body_spans: Dict[str, Tuple[int, int]] = {}
    cursor = ctx_start
    for ln in ctx_lines:
        m = line_re.match(ln)
        if m is None:
            raise ValueError(f"[{sample_key}] Malformed utterance prefix in Context line: {ln!r}.")
        tag = m.group(1)
        if tag in ctx_body_spans:
            raise ValueError(f"[{sample_key}] Duplicate utterance tag {tag!r} in Context.")
        body_s = cursor + m.end()
        body_e = cursor + len(ln)
        ctx_tags.append(tag)
        ctx_body_spans[tag] = (body_s, body_e)
        cursor += len(ln) + 1  # +1 for '\n'

    if cursor - 1 != i_str:
        raise ValueError(f"[{sample_key}] Context cursor alignment mismatch ({cursor - 1} != {i_str}).")

    # 校验回复链节点顺序：首节点必须为 <root>，后续节点必须为严格递增的正整数 <uN>
    if ctx_tags[0] != "<root>":
        raise ValueError(f"[{sample_key}] Context reply chain must start with '<root>', got {ctx_tags[0]!r}.")
    prev_uid = 0
    for tag in ctx_tags[1:]:
        um = _UTT_ID_TAG_RE.match(tag)
        if um is None:
            raise ValueError(f"[{sample_key}] Non-initial Context tag must be <uN>, got {tag!r}.")
        uid = int(um.group(1))
        if uid <= prev_uid:
            raise ValueError(
                f"[{sample_key}] Non-increasing utterance IDs in Context reply chain: {ctx_tags}."
            )
        prev_uid = uid

    # 校验回复图 entity_list 与 triple_list（逐节点完整链拓扑校验，拦截任何祖先环路或断链）
    ent_m = _ENTITY_LIST_RE.search(str_block)
    if ent_m is None:
        raise ValueError(f"[{sample_key}] Missing entity_list in Replying structure.")
    ent_tags = _ENTITY_TAG_RE.findall(ent_m.group(1))
    if ent_tags != ctx_tags:
        raise ValueError(f"[{sample_key}] entity_list {ent_tags} != Context tags {ctx_tags}.")

    edges_raw = _REPLY_EDGE_RE.findall(str_block)
    if len(edges_raw) != len(ctx_tags) or str_block.count("->") != len(edges_raw):
        raise ValueError(
            f"[{sample_key}] Edge count ({len(edges_raw)}, arrows={str_block.count('->')}) "
            f"!= Context node count ({len(ctx_tags)})."
        )
    edges: Dict[str, str] = {}
    for src, dst in edges_raw:
        if src in edges:
            raise ValueError(f"[{sample_key}] Duplicate outgoing reply edge for {src!r}.")
        edges[src] = dst

    if set(edges.keys()) != set(ctx_tags):
        raise ValueError(f"[{sample_key}] Reply graph source set {sorted(edges.keys())} != Context tags {ctx_tags}.")
    if edges_raw[0] != ("<root>", "<root>") or edges.get("<root>") != "<root>":
        raise ValueError(
            f"[{sample_key}] Root self-loop violated in reply graph: first_edge={edges_raw[0]!r}, root_target={edges.get('<root')!r}."
        )
    for k in range(1, len(ctx_tags)):
        child_tag = ctx_tags[k]
        expected_parent_tag = ctx_tags[k - 1]
        if edges_raw[k] != (child_tag, expected_parent_tag) or edges.get(child_tag) != expected_parent_tag:
            raise ValueError(
                f"[{sample_key}] Full reply-chain invariant violated at index {k}: "
                f"expected ({child_tag!r} -> {expected_parent_tag!r}), got {edges_raw[k]!r}."
            )

    cur_tag = ctx_tags[-1]
    curr_span = ctx_body_spans[cur_tag]
    if cur_tag == "<root>":
        if len(ctx_tags) != 1:
            raise ValueError(f"[{sample_key}] Invalid <root> reply structure: tags={ctx_tags}.")
        return curr_span, None, lang

    par_target = ctx_tags[-2]
    parent_span = ctx_body_spans[par_target]
    if not (0 <= parent_span[0] <= parent_span[1] < curr_span[0] <= curr_span[1]):
        raise ValueError(
            f"[{sample_key}] Overlapping or misordered Context character spans: parent={parent_span}, current={curr_span}."
        )
    return curr_span, parent_span, lang


def map_char_span_to_token_span(
    prompt_text: str,
    prompt_ids: List[int],
    offsets: List[Tuple[int, int]],
    char_span: Optional[Tuple[int, int]],
    special_ids: set,
    stats: Optional[Counter] = None,
    sample_key: str = "",
) -> Tuple[int, int]:
    """
    将 prompt_text 内的纯正文字符区间 [body_cs, body_ce) 映射为未截断 token 半开区间 [ts, te)。
    严格执行冻结规格 2.① 边界规则：
      - 取正长度且与正文有交集的连续 token；
      - 边界 token 仅多覆盖前导分隔空格（' '）或尾随换行（'\\r'/'\\n'/' '）且正文内含非空白字符时保留并计数；
      - 与说话人、冒号、标签等非空白前缀/后缀粘连的边界 token 排除并计数；
      - 纯空白分隔符与特殊 token 不入池；
      - 内部索引断裂或非空白字符覆盖缺口直接报错；
      - 过滤后为空则返回 [-1, -1] 并计数。
    """
    if char_span is None:
        return (-1, -1)
    body_cs, body_ce = char_span
    if body_cs >= body_ce or not prompt_text[body_cs:body_ce].strip():
        if stats is not None:
            stats["empty_raw_body"] += 1
        return (-1, -1)

    hits: List[int] = []
    for idx, (cs, ce) in enumerate(offsets):
        if ce <= cs:
            continue
        if cs < body_ce and ce > body_cs:
            hits.append(idx)

    if not hits:
        if stats is not None:
            stats["no_intersecting_tokens"] += 1
        return (-1, -1)

    # 校验 token 索引连续性与字符覆盖无内部断裂
    if hits != list(range(hits[0], hits[-1] + 1)):
        raise ValueError(f"[{sample_key}] Non-contiguous token indices for span {char_span}: {hits}.")
    first_cov = max(offsets[hits[0]][0], body_cs)
    if prompt_text[body_cs:first_cov].strip():
        raise ValueError(f"[{sample_key}] Uncovered leading non-whitespace chars in body {char_span}.")
    prev_ce = offsets[hits[0]][1]
    for k in hits[1:]:
        cs_k, ce_k = offsets[k]
        if cs_k > prev_ce and prompt_text[prev_ce:cs_k].strip():
            raise ValueError(f"[{sample_key}] Internal character coverage gap [{prev_ce}, {cs_k}) in {char_span}.")
        if ce_k > prev_ce:
            prev_ce = ce_k
    last_cov = min(prev_ce, body_ce)
    if prompt_text[last_cov:body_ce].strip():
        raise ValueError(f"[{sample_key}] Uncovered trailing non-whitespace chars in body {char_span}.")

    # 左边界粘连与纯空白检查
    while hits:
        k0 = hits[0]
        cs0, ce0 = offsets[k0]
        if prompt_ids[k0] in special_ids:
            hits.pop(0)
            if stats is not None:
                stats["special_boundary_excluded"] += 1
            continue
        in_s, in_e = max(cs0, body_cs), min(ce0, body_ce)
        inside_txt = prompt_text[in_s:in_e]
        if not inside_txt.strip():
            hits.pop(0)
            if stats is not None:
                stats["pure_delimiter_boundary_excluded"] += 1
            continue
        if cs0 < body_cs:
            extra_left = prompt_text[cs0:body_cs]
            if all(ch == " " for ch in extra_left):
                if stats is not None:
                    stats["left_space_merged_kept"] += 1
                break
            else:
                hits.pop(0)
                if stats is not None:
                    stats["left_prefix_glued_excluded"] += 1
                continue
        break

    # 右边界粘连与纯空白检查
    while hits:
        k1 = hits[-1]
        cs1, ce1 = offsets[k1]
        if prompt_ids[k1] in special_ids:
            hits.pop()
            if stats is not None:
                stats["special_boundary_excluded"] += 1
            continue
        in_s, in_e = max(cs1, body_cs), min(ce1, body_ce)
        inside_txt = prompt_text[in_s:in_e]
        if not inside_txt.strip():
            hits.pop()
            if stats is not None:
                stats["pure_delimiter_boundary_excluded"] += 1
            continue
        if ce1 > body_ce:
            extra_right = prompt_text[body_ce:ce1]
            if all(ch in " \r\n" for ch in extra_right):
                if stats is not None:
                    stats["right_newline_merged_kept"] += 1
                break
            else:
                hits.pop()
                if stats is not None:
                    stats["right_suffix_glued_excluded"] += 1
                continue
        break

    if not hits:
        if stats is not None:
            stats["empty_after_boundary_filter"] += 1
        return (-1, -1)

    if hits[-1] - hits[0] + 1 != len(hits):
        raise ValueError(f"[{sample_key}] Span became non-contiguous after boundary filtering: {hits}.")
    for k in hits:
        if prompt_ids[k] in special_ids:
            raise ValueError(f"[{sample_key}] Special token {prompt_ids[k]} found inside body span {hits}.")

    if stats is not None:
        stats["valid_span"] += 1
    return (hits[0], hits[-1] + 1)


def apply_left_truncation_to_span(span: Tuple[int, int], overflow: int, l_orig: int, l_prompt: int) -> Tuple[int, int]:
    """
    原半开区间 [s, e) 任一 token 被左截断（s < overflow）即整段置为 [-1, -1] 失效，否则整体平移 -overflow。
    """
    s, e = span
    if s == -1 and e == -1:
        return (-1, -1)
    if not (0 <= s < e <= l_orig):
        raise ValueError(f"Span [{s}, {e}) invalid prior to left truncation (L_orig={l_orig}).")
    if s < overflow:
        return (-1, -1)
    ns, ne = s - overflow, e - overflow
    if not (0 <= ns < ne <= l_prompt):
        raise ValueError(f"Truncated span [{ns}, {ne}) out of range for L_prompt={l_prompt}.")
    return (ns, ne)


def build_prompt_ids_and_reply_meta(
    tokenizer,
    prefix: str,
    raw_input: str,
    task_name: str,
    max_source_length: int,
    stats: Optional[Counter] = None,
    sample_key: str = "",
) -> Tuple[str, List[int], List[int], List[int]]:
    """
    统一完成 chat 模板封装、fast 分词 + offset_mapping 跨度定位、以及手工左截断。
    返回 (prompt_text, orig_prompt_ids, truncated_prompt_ids, reply_meta_5)。
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Frozen Phase-1 spec requires a fast tokenizer supporting return_offsets_mapping=True.")

    query = prefix + raw_input
    prompt_msgs = [{"role": "user", "content": query}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )

    q_pos = prompt_text.find(query)
    if q_pos == -1 or prompt_text.find(query, q_pos + 1) != -1:
        raise ValueError(f"[{sample_key}] Could not uniquely locate user query inside chat template.")
    raw_offset = q_pos + len(prefix)
    if prompt_text[raw_offset : raw_offset + len(raw_input)] != raw_input:
        raise ValueError(f"[{sample_key}] Raw input slice mismatch inside chat template.")

    curr_raw_span, par_raw_span, _ = parse_context_utterance_char_spans(
        raw_input, task_name=task_name, sample_key=sample_key
    )
    curr_char_span = (curr_raw_span[0] + raw_offset, curr_raw_span[1] + raw_offset) if curr_raw_span else None
    par_char_span = (par_raw_span[0] + raw_offset, par_raw_span[1] + raw_offset) if par_raw_span else None

    enc = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=False,
        padding=False,
        return_offsets_mapping=True,
    )
    orig_ids: List[int] = list(enc["input_ids"])
    offsets: List[Tuple[int, int]] = [tuple(x) for x in enc["offset_mapping"]]
    l_orig = len(orig_ids)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    if task_name == "reply":
        orig_u = (-1, -1)
        orig_p = (-1, -1)
    else:
        orig_u = map_char_span_to_token_span(
            prompt_text, orig_ids, offsets, curr_char_span, special_ids, stats=stats, sample_key=sample_key + ":curr"
        )
        orig_p = map_char_span_to_token_span(
            prompt_text, orig_ids, offsets, par_char_span, special_ids, stats=stats, sample_key=sample_key + ":par"
        )

    overflow = max(0, l_orig - max_source_length)
    trunc_ids = orig_ids[overflow:]
    l_prompt = len(trunc_ids)
    if l_prompt <= 0:
        raise ValueError(f"[{sample_key}] Empty prompt_ids after truncation.")

    if overflow > 0 and stats is not None:
        stats["prompt_left_truncated"] += 1

    us, ue = apply_left_truncation_to_span(orig_u, overflow, l_orig, l_prompt)
    ps, pe = apply_left_truncation_to_span(orig_p, overflow, l_orig, l_prompt)
    if us >= 0 and ps >= 0 and pe > us:
        raise ValueError(
            f"[{sample_key}] Overlapping parent/current token spans after mapping/truncation: "
            f"parent=[{ps}, {pe}), current=[{us}, {ue})."
        )

    if stats is not None and task_name != "reply":
        if orig_u != (-1, -1) and (us, ue) == (-1, -1):
            stats["curr_invalidated_by_truncation"] += 1
        if orig_p != (-1, -1) and (ps, pe) == (-1, -1):
            stats["parent_invalidated_by_truncation"] += 1

    reply_meta = [us, ue, ps, pe, l_prompt]
    return prompt_text, orig_ids, trunc_ids, reply_meta


# 训练预处理：把一批提示词和标准答案整理为模型输入、生成标签、task_id 与 reply_meta。
class qwen2_train(object):
    def __init__(self, data_args, model_args, prompt_column,
                 response_column, history_column, prefix, tokenizer,
                 task=False, department=False) -> None:
        self.data_args = data_args
        self.model_args = model_args
        self.prompt_column = prompt_column
        self.response_column = response_column
        self.history_column = history_column
        self.prefix = prefix
        self.tokenizer = tokenizer
        self.task = task
        self.department = department
        self.span_stats = Counter()

    def __call__(self, examples):
        max_seq_len = self.data_args.max_source_length + self.data_args.max_target_length
        model_inputs = {"input_ids": [], "labels": []}

        if self.task:
            model_inputs["task_id"] = []
            model_inputs["reply_meta"] = []
            task_dict = load_task_str2id()

        doc_ids = examples.get("doc_id", None)
        utt_ids = examples.get("utt_id", None)

        n_rows = len(examples[self.prompt_column])
        for i in range(n_rows):
            skey = f"train:{i}"
            if doc_ids is not None and utt_ids is not None:
                skey = f"train:doc={doc_ids[i]}:utt={utt_ids[i]}"
            raw_input = examples[self.prompt_column][i]
            answer = examples[self.response_column][i]
            if not isinstance(raw_input, str) or not raw_input.strip():
                raise ValueError(f"[{skey}] Empty or non-string prompt in qwen2_train (silent row drop forbidden).")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"[{skey}] Empty or non-string target response in qwen2_train (silent row drop forbidden).")

            query = self.prefix + raw_input
            if self.task:
                task_name = examples["task_dataset"][i]
                if task_name not in task_dict:
                    raise ValueError(f"[{skey}] Unknown task_dataset={task_name!r}; expected one of {sorted(task_dict.keys())}.")
                prompt_text, orig_prompt_ids, prompt_ids, reply_meta = build_prompt_ids_and_reply_meta(
                    self.tokenizer,
                    self.prefix,
                    raw_input,
                    task_name=task_name,
                    max_source_length=self.data_args.max_source_length,
                    stats=self.span_stats,
                    sample_key=f"{skey}:task={task_name}",
                )
            else:
                prompt_msgs = [{"role": "user", "content": query}]
                prompt_text = self.tokenizer.apply_chat_template(
                    prompt_msgs, tokenize=False, add_generation_prompt=True
                )
                orig_prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
                overflow = max(0, len(orig_prompt_ids) - self.data_args.max_source_length)
                prompt_ids = orig_prompt_ids[overflow:]
                reply_meta = None

            full_msgs = [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]
            full_text = self.tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )
            orig_full_ids = self.tokenizer(full_text, add_special_tokens=False).input_ids

            # 严格验证完整序列前缀与未截断提示词 token 逐位相等，禁止用答案长度反推提示边界
            if orig_full_ids[:len(orig_prompt_ids)] != orig_prompt_ids:
                raise ValueError(
                    f"[{skey}] Chat template prefix mismatch: full_ids[:len(prompt_ids)] != prompt_ids."
                )

            overflow = len(orig_prompt_ids) - len(prompt_ids)
            full_ids = orig_full_ids[overflow:]
            if len(full_ids) > max_seq_len:
                full_ids = full_ids[:max_seq_len]
            if len(full_ids) <= len(prompt_ids):
                raise ValueError(
                    f"[{skey}] Supervised response is empty after tokenization/truncation "
                    f"(full_len={len(full_ids)}, prompt_len={len(prompt_ids)}, max_seq_len={max_seq_len})."
                )

            input_tensor = torch.tensor(full_ids, dtype=torch.long)
            label_tensor = input_tensor.clone()
            label_tensor[:len(prompt_ids)] = -100
            if int(label_tensor[len(prompt_ids)].item()) == -100:
                raise ValueError(f"[{skey}] First answer token unexpectedly equals -100.")

            model_inputs["input_ids"].append(input_tensor)
            model_inputs["labels"].append(label_tensor)

            if self.task:
                model_inputs["task_id"].append(task_dict[task_name])
                model_inputs["reply_meta"].append(torch.tensor(reply_meta, dtype=torch.long))

        if len(model_inputs["input_ids"]) != n_rows:
            raise RuntimeError(f"qwen2_train output count {len(model_inputs['input_ids'])} != input batch count {n_rows}.")
        return model_inputs


# 生成评估预处理：统一手工左截断源提示，移除 map 阶段预填充，仅由最终 EvalSeq2SeqCollator 左填充一次。
class qwen2_eval(object):
    def __init__(self, data_args, model_args, prompt_column,
                 response_column, history_column, prefix, tokenizer,
                 task=False, department=False) -> None:
        self.data_args = data_args
        self.model_args = model_args
        self.prompt_column = prompt_column
        self.response_column = response_column
        self.history_column = history_column
        self.prefix = prefix
        self.tokenizer = tokenizer
        self.task = task
        self.department = department
        self.span_stats = Counter()

    def __call__(self, examples):
        input_ids_list: List[List[int]] = []
        attention_mask_list: List[List[int]] = []
        targets: List[str] = []

        if self.task:
            task_ids: List[int] = []
            reply_metas: List[List[int]] = []
            task_dict = load_task_str2id()

        doc_ids = examples.get("doc_id", None)
        utt_ids = examples.get("utt_id", None)

        n_rows = len(examples[self.prompt_column])
        for i in range(n_rows):
            skey = f"eval:{i}"
            if doc_ids is not None and utt_ids is not None:
                skey = f"eval:doc={doc_ids[i]}:utt={utt_ids[i]}"
            raw_input = examples[self.prompt_column][i]
            if not isinstance(raw_input, str) or not raw_input.strip():
                raise ValueError(f"[{skey}] Empty or non-string prompt in qwen2_eval (silent row drop forbidden).")
            answer = examples[self.response_column][i] or "filled in !"

            if self.task:
                task_name = examples["task_dataset"][i]
                if task_name not in task_dict:
                    raise ValueError(f"[{skey}] Unknown task_dataset={task_name!r}; expected one of {sorted(task_dict.keys())}.")
                _, _, prompt_ids, reply_meta = build_prompt_ids_and_reply_meta(
                    self.tokenizer,
                    self.prefix,
                    raw_input,
                    task_name=task_name,
                    max_source_length=self.data_args.max_source_length,
                    stats=self.span_stats,
                    sample_key=f"{skey}:task={task_name}",
                )
                task_ids.append(task_dict[task_name])
                reply_metas.append(reply_meta)
            else:
                query = self.prefix + raw_input
                prompt_text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": query}], tokenize=False, add_generation_prompt=True
                )
                orig_ids = self.tokenizer(prompt_text, add_special_tokens=False, truncation=False, padding=False).input_ids
                overflow = max(0, len(orig_ids) - self.data_args.max_source_length)
                prompt_ids = orig_ids[overflow:]

            input_ids_list.append(prompt_ids)
            attention_mask_list.append([1] * len(prompt_ids))
            targets.append(answer)

        if len(input_ids_list) != n_rows:
            raise RuntimeError(f"qwen2_eval output count {len(input_ids_list)} != input batch count {n_rows}.")

        labels = self.tokenizer(
            targets,
            add_special_tokens=False,
            max_length=self.data_args.max_target_length,
            truncation=True,
        )
        if self.data_args.ignore_pad_token_for_loss:
            labels["input_ids"] = [
                [(tok if tok != self.tokenizer.pad_token_id else -100) for tok in seq]
                for seq in labels["input_ids"]
            ]

        model_inputs = {
            "input_ids": input_ids_list,
            "attention_mask": attention_mask_list,
            "labels": labels["input_ids"],
        }
        if self.task:
            model_inputs["task_id"] = task_ids
            model_inputs["reply_meta"] = reply_metas
        return model_inputs
