# -*- coding: utf-8 -*-
"""
把 LLM 的逐语句文本输出还原成 DiaASQ 的 span 下标格式，然后调用 DiaASQ 官方评测脚本 (src/run_eval.py)
计算 Target/Aspect/Opinion、T-A/T-O/A-O、Quadruple(Micro)、Triplet(Iden) 的 P/R/F1，
另外额外报告 Non-opinion Detection (NOD) 的指标。

预测文件：src/MLoRA/main.py --do_predict 输出的 test_predictions.json（jsonl，"target" 字段即模型输出）
自检：把 data/xx/task/test_all.json 本身当作“预测”喂进来（target 就是金标），得到的是“文本->span 还原”的上限，应接近 100。

用法:
  python tools/evaluate.py --pred results/pred/en/test_predictions.json --gold ../DiaASQ/data/dataset/jsons_en/test.json --lang en
  python tools/evaluate.py --pred data/en/task/test_all.json --gold ../DiaASQ/data/dataset/jsons_en/test.json --lang en   # oracle 自检
"""
import argparse
import copy
import importlib.util
import json
import os
import re
import sys
import tempfile
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_data import NON_OPINION, NONE_ANS, NOT_MENTIONED, POLARITY, reply_chain, token_sent_ids  # noqa: E402

PAREN = re.compile(r"\(([^()]*)\)")
CLAUSE_STOP = {".", "?", "!", ";", "。", "？", "！", "；"}
COMMA_STOP = {",", "，", "、"}


def _split_ways(parts, k):
    """把列表 parts 切成 k 个非空连续子段的所有切法。"""
    if k == 1:
        yield [", ".join(parts)]
        return
    for i in range(1, len(parts) - k + 2):
        head = ", ".join(parts[:i])
        for tail in _split_ways(parts[i:], k - 1):
            yield [head] + tail


def parse_items(text, n, span_checker=None):
    """解析 '(a, b, c, d), (...)' -> [[a,b,c,d], ...]，元素内部含逗号时结合原文存在性消歧。"""
    res = []
    for g in PAREN.findall(text or ""):
        parts = [p.strip().strip("'\"") for p in re.split(r",\s*|，\s*", g)]
        parts = [p for p in parts if p != ""] if n == 1 else parts
        if len(parts) < n:
            continue
        if len(parts) > n:
            if n == 4:
                pol = parts[-1]
                body = parts[:-1]
                chosen = None
                if span_checker is not None and len(body) <= 8:
                    for cand in _split_ways(body, 3):
                        if all(span_checker(x) for x in cand):
                            chosen = cand + [pol]
                            break
                parts = chosen if chosen is not None else [parts[0], ", ".join(parts[1:-2]), parts[-2], pol]
            elif n == 2:
                chosen = None
                if span_checker is not None and len(parts) <= 7:
                    for cand in _split_ways(parts, 2):
                        if all(span_checker(x) for x in cand):
                            chosen = cand
                            break
                parts = chosen if chosen is not None else [parts[0], ", ".join(parts[1:])]
            else:
                parts = [", ".join(parts)]
        res.append(parts)
    return res


def norm(s):
    return re.sub(r"\s+", "", s)


def find_span(text, utt_order, tokens, sent_ids):
    """在 utt_order 指定的语句顺序里找 text 的 token span（左闭右开，全局下标）。"""
    tgt = norm(text)
    if not tgt:
        return None
    for lower in (False, True):
        t = tgt.lower() if lower else tgt
        for u in utt_order:
            idx = [i for i, s in enumerate(sent_ids) if s == u]
            for a in range(len(idx)):
                acc = ""
                for b in range(a, len(idx)):
                    tok = tokens[idx[b]]
                    acc += tok.lower() if lower else tok
                    if acc == t:
                        return idx[a], idx[b] + 1
                    if len(acc) >= len(t) or not t.startswith(acc):
                        break
    return None


def _boundary_ok(tokens, sent_ids, idx, a, b):
    """防止在中文逐字切分或型号缩写中把 '12X'/'11u' 半截劈成 '12'/'11'。"""
    first_tok = tokens[idx[a]]
    last_tok = tokens[idx[b]]
    if first_tok and first_tok[0].isascii() and first_tok[0].isalnum() and a > 0:
        prev_tok = tokens[idx[a - 1]]
        if prev_tok and prev_tok[-1].isascii() and prev_tok[-1].isalnum():
            # 仅在中文单字符逐字切分（单字符 token）下视为同一英文/数字串内部
            if len(first_tok) == 1 and len(prev_tok) == 1:
                return False
    if last_tok and last_tok[-1].isascii() and last_tok[-1].isalnum() and b + 1 < len(idx):
        next_tok = tokens[idx[b + 1]]
        if next_tok and next_tok[0].isascii() and next_tok[0].isalnum():
            if len(last_tok) == 1 and len(next_tok) == 1:
                return False
    return True


def find_all_spans(text, utts, tokens, sent_ids):
    """返回 text 在给定语句集合中的所有出现位置（优先满足字母数字完整词边界）。"""
    tgt = norm(text)
    res = []
    if not tgt:
        return res
    for strict_boundary in (True, False):
        for lower in (False, True):
            t = tgt.lower() if lower else tgt
            for u in utts:
                idx = [i for i, s in enumerate(sent_ids) if s == u]
                for a in range(len(idx)):
                    acc = ""
                    for b in range(a, len(idx)):
                        tok = tokens[idx[b]]
                        acc += tok.lower() if lower else tok
                        if acc == t:
                            if not strict_boundary or _boundary_ok(tokens, sent_ids, idx, a, b):
                                res.append((idx[a], idx[b] + 1))
                            break
                        if len(acc) >= len(t) or not t.startswith(acc):
                            break
            if res:
                return res
    return res


def _candidates_for_elem(text, u, chain, n_utts, tokens, sent_ids, prefer_own=False):
    """按对话因果顺序收集候选 span：当前句(可选) -> 回复祖先链 -> 历史前文(<=u) -> 全对话。"""
    scopes = []
    if prefer_own:
        scopes.append([u])
    scopes.append(chain)
    hist = [i for i in range(u + 1) if i not in chain]
    if hist:
        scopes.append(chain + hist)
    scopes.append(list(range(n_utts)))
    for sc in scopes:
        c = find_all_spans(text, sc, tokens, sent_ids)
        if c:
            return c
    return []


def _spans_conflict(s_inner, s_outer, allow_contain=False):
    """判断两个 span 是否冲突；比较句中短 Target/Aspect 可能真包含于长 Opinion 内。"""
    if s_inner[0] == -1 or s_outer[0] == -1:
        return False
    if s_inner == s_outer:
        return True
    overlap = s_inner[0] < s_outer[1] and s_outer[0] < s_inner[1]
    if not overlap:
        return False
    if allow_contain and s_outer[0] <= s_inner[0] and s_inner[1] <= s_outer[1]:
        if (s_inner[1] - s_inner[0]) < (s_outer[1] - s_outer[0]):
            return False
    return True


def _pair_dist(s1, s2, tokens, sent_ids, chain_pos):
    """计算两个候选 span 之间的句法与对话回复距离（越小越紧密）。"""
    u1, u2 = sent_ids[s1[0]], sent_ids[s2[0]]
    if u1 == u2:
        lo, hi = (s1[1], s2[0]) if s1[1] <= s2[0] else (s2[1], s1[0])
        gap = max(0, hi - lo)
        mid = tokens[max(0, lo):max(0, hi)]
        n_clause = sum(1 for tok in mid if tok in CLAUSE_STOP)
        n_comma = sum(1 for tok in mid if tok in COMMA_STOP)
        return gap + 25.0 * n_clause + 3.0 * n_comma
    # 跨语句：优先回复链内且跳数越近越好
    if u1 in chain_pos and u2 in chain_pos:
        hop = abs(chain_pos[u1] - chain_pos[u2])
        return 48.0 + 15.0 * hop + 0.02 * abs(s1[0] - s2[0])
    return 110.0 + 15.0 * abs(u1 - u2) + 0.02 * abs(s1[0] - s2[0])


def joint_quad_spans(t, a, o, dia, u, lang, tokens, sent_ids):
    """联合消歧定位 (Target, Aspect, Opinion) 的最优 span 组合，解决同句/跨句重复词错配。"""
    chain = reply_chain(dia["replies"], u)
    chain_pos = {uid: idx for idx, uid in enumerate(chain)}
    n_utts = len(dia["sentences"])

    miss_t = is_missing(t, lang)
    miss_a = is_missing(a, lang)
    miss_o = is_missing(o, lang)

    cand_o = [(-1, -1)] if miss_o else _candidates_for_elem(o, u, chain, n_utts, tokens, sent_ids, prefer_own=True)
    cand_a = [(-1, -1)] if miss_a else _candidates_for_elem(a, u, chain, n_utts, tokens, sent_ids, prefer_own=False)
    cand_t = [(-1, -1)] if miss_t else _candidates_for_elem(t, u, chain, n_utts, tokens, sent_ids, prefer_own=False)

    if not cand_o or not cand_a or not cand_t:
        return None

    best = None
    best_cost = float("inf")
    for allow_overlap in (False, True):
        for so in cand_o:
            for sa in cand_a:
                if not allow_overlap and _spans_conflict(sa, so, allow_contain=True):
                    continue
                d_ao = 0.0 if (sa[0] == -1 or so[0] == -1) else _pair_dist(sa, so, tokens, sent_ids, chain_pos)
                if sa[0] != -1 and so[0] != -1 and sent_ids[sa[0]] == sent_ids[so[0]] and sa[1] <= so[0]:
                    d_ao -= 0.15  # 同句等距时轻微偏好 Aspect 在前、Opinion 在后（如“屏幕 烂”）
                for st in cand_t:
                    if not allow_overlap and (
                        _spans_conflict(st, so, allow_contain=True) or _spans_conflict(st, sa, allow_contain=False)
                    ):
                        continue
                    cost = 2.2 * d_ao
                    if st[0] != -1 and sa[0] != -1:
                        cost += 0.9 * _pair_dist(st, sa, tokens, sent_ids, chain_pos)
                    if st[0] != -1 and so[0] != -1:
                        cost += 0.9 * _pair_dist(st, so, tokens, sent_ids, chain_pos)
                    # 微弱平局打破：优先更靠近当前语句 u 的位置
                    for sp in (so, sa, st):
                        if sp[0] != -1 and sent_ids[sp[0]] == u:
                            cost -= 0.5
                    if cost < best_cost:
                        best_cost = cost
                        best = (st, sa, so)
        if best is not None:
            break
    return best


def joint_pair_spans(x, y, dia, u, lang, tokens, sent_ids):
    """联合消歧定位二元组 (x, y) 的最优 span 组合（y 通常在当前句 u，x 在当前句或祖先链）。"""
    if is_missing(x, lang) or is_missing(y, lang):
        return None
    chain = reply_chain(dia["replies"], u)
    chain_pos = {uid: idx for idx, uid in enumerate(chain)}
    n_utts = len(dia["sentences"])

    cand_y = _candidates_for_elem(y, u, chain, n_utts, tokens, sent_ids, prefer_own=True)
    cand_x = _candidates_for_elem(x, u, chain, n_utts, tokens, sent_ids, prefer_own=False)
    if not cand_x or not cand_y:
        return None

    best = None
    best_cost = float("inf")
    for allow_overlap in (False, True):
        for sy in cand_y:
            for sx in cand_x:
                if not allow_overlap and _spans_conflict(sx, sy, allow_contain=True):
                    continue
                cost = _pair_dist(sx, sy, tokens, sent_ids, chain_pos)
                if sent_ids[sx[0]] == sent_ids[sy[0]] and sx[1] <= sy[0]:
                    cost -= 0.15
                if cost < best_cost:
                    best_cost = cost
                    best = (sx, sy)
        if best is not None:
            break
    return best


def nearest_span(text, dia, u, anchor, tokens, sent_ids):
    """优先在回复链(当前语句及祖先)中找，取离 anchor（意见位置）最近的出现；找不到再全对话搜索。"""
    chain = reply_chain(dia["replies"], u)
    for scope in (chain, list(range(len(dia["sentences"])))):
        c = find_all_spans(text, scope, tokens, sent_ids)
        if c:
            if anchor is None:
                return c[0]
            return min(c, key=lambda s: abs(s[0] - anchor))
    return None


def search_order(dia, u):
    chain = reply_chain(dia["replies"], u)[::-1]  # 当前语句 -> 父 -> ... -> root
    rest = [i for i in range(len(dia["sentences"])) if i not in chain]
    return chain + rest


def is_missing(x, lang):
    return norm(x).lower() in {norm(NOT_MENTIONED["en"]).lower(), norm(NOT_MENTIONED["zh"]), "none", "无", ""}


def pol_from_text(p):
    p = p.strip().lower()
    for lang in ("en", "zh"):
        for k, v in POLARITY[lang].items():
            if p == v.lower():
                return k
    if p.startswith("pos") or "积极" in p:
        return "pos"
    if p.startswith("neg") or "消极" in p:
        return "neg"
    return "other"


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_official_eval(diaasq_root):
    path = os.path.join(diaasq_root, "src", "run_eval.py")
    spec = importlib.util.spec_from_file_location("diaasq_run_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", required=True, help="DiaASQ 原始 test.json")
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    ap.add_argument("--diaasq_root", default="../DiaASQ")
    ap.add_argument("--elements_from", choices=["auto", "quad"], default="auto",
                    help="auto: 若预测文件里有单元素/二元组任务则用它们计算 T/A/O 与 Pair；quad: 一律从四元组推出")
    ap.add_argument("--save_pred", default=None, help="保存还原后的 DiaASQ 格式预测文件")
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    gold_by_id = {d["doc_id"]: d for d in gold}
    preds = load_jsonl(args.pred)

    by_doc = defaultdict(list)
    for r in preds:
        by_doc[r["doc_id"]].append(r)
    has_task = {r["task_dataset"] for r in preds}

    out = []
    miss = defaultdict(int)
    text_quads = defaultdict(set)
    nod = dict(tp=0, fp=0, fn=0)
    non_op = {norm(NON_OPINION["en"]).lower(), norm(NON_OPINION["zh"])}

    for doc_id, dia in gold_by_id.items():
        tokens = " ".join(dia["sentences"]).split()
        sid = token_sent_ids(dia)
        rec = {"doc_id": doc_id, "triplets": [], "targets": [], "aspects": [], "opinions": [],
               "ta": [], "to": [], "ao": []}
        gold_quad_utts = {sid[q[4] if q[4] != -1 else (q[0] if q[0] != -1 else q[2])]
                          for q in dia["triplets"] if not (q[0] == q[2] == q[4] == -1) and q[6] != -1}

        for r in by_doc.get(doc_id, []):
            u, task, text = r["utt_id"], r["task_dataset"], r["target"]
            order = search_order(dia, u)
            own = [u]

            def span(x, where):
                if is_missing(x, args.lang):
                    return (-1, -1)
                sp = find_span(x, where, tokens, sid)
                if sp is None:
                    miss[task] += 1
                    return None
                return sp

            all_utts = list(range(len(dia["sentences"])))
            checker = lambda x: is_missing(x, args.lang) or bool(find_all_spans(x, all_utts, tokens, sid))

            if task == "quadruples":
                quad_items = parse_items(text, 4, span_checker=checker)
                pred_non = norm(text).lower() in non_op or not quad_items
                gold_non = u not in gold_quad_utts
                nod["tp"] += int(pred_non and gold_non)
                nod["fp"] += int(pred_non and not gold_non)
                nod["fn"] += int((not pred_non) and gold_non)
                for t, a, o, p in quad_items:
                    matched = joint_quad_spans(t, a, o, dia, u, args.lang, tokens, sid)
                    if matched is None:
                        miss[task] += 1
                        continue
                    st, sa, so = matched
                    if so == (-1, -1) and not is_missing(o, args.lang):
                        miss[task] += 1
                        continue
                    rec["triplets"].append([*st, *sa, *so, pol_from_text(p), t, a, o])
                    text_quads[doc_id].add((norm(t).lower(), norm(a).lower(), norm(o).lower(), pol_from_text(p)))
            elif task in ("targets", "aspects", "opinions"):
                for (x,) in parse_items(text, 1):
                    if is_missing(x, args.lang):
                        continue
                    # 同一语句中同一文本多次出现时全部计入
                    for sp in find_all_spans(x, own, tokens, sid) or [span(x, order)]:
                        if sp and sp[0] != -1:
                            rec[task].append([*sp, x])
            elif task in ("target-aspect", "target-opinion", "aspect-opinion"):
                key = {"target-aspect": "ta", "target-opinion": "to", "aspect-opinion": "ao"}[task]
                for x, y in parse_items(text, 2, span_checker=checker):
                    matched_pair = joint_pair_spans(x, y, dia, u, args.lang, tokens, sid)
                    if matched_pair is not None:
                        s1, s2 = matched_pair
                        rec[key].append([*s1, *s2])

        # 没有对应任务的预测时，从四元组推出元素与二元组
        q = [x for x in rec["triplets"]]
        derive = args.elements_from == "quad"
        if derive or "targets" not in has_task:
            rec["targets"] = [[x[0], x[1]] for x in q if x[0] != -1]
        if derive or "aspects" not in has_task:
            rec["aspects"] = [[x[2], x[3]] for x in q if x[2] != -1]
        if derive or "opinions" not in has_task:
            rec["opinions"] = [[x[4], x[5]] for x in q if x[4] != -1]
        if derive or "target-aspect" not in has_task:
            rec["ta"] = [x[0:4] for x in q if -1 not in x[0:4]]
        if derive or "target-opinion" not in has_task:
            rec["to"] = [x[0:2] + x[4:6] for x in q if -1 not in x[0:2] + x[4:6]]
        if derive or "aspect-opinion" not in has_task:
            rec["ao"] = [x[2:6] for x in q if -1 not in x[2:6]]
        out.append(rec)

    tmp = args.save_pred or os.path.join(tempfile.gettempdir(), "tacomoe_pred_diaasq.json")
    json.dump(out, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)

    ev = load_official_eval(args.diaasq_root)
    cfg = argparse.Namespace(pred_file=tmp, gold_file=args.gold)
    ev.Template(cfg).forward(print_line=True)

    # 文本级四元组匹配（不依赖 span 还原；oracle 下应为 100）
    tp = fp = fn = 0
    nm = {norm(NOT_MENTIONED["en"]).lower(), norm(NOT_MENTIONED["zh"])}
    for doc_id, dia in gold_by_id.items():
        g = set()
        for q in dia["triplets"]:
            if q[6] == -1 or (q[0] == q[2] == q[4] == -1):
                continue
            t = norm(str(q[7])).lower() if q[0] != -1 else norm(NOT_MENTIONED[args.lang]).lower()
            a = norm(str(q[8])).lower() if q[2] != -1 else norm(NOT_MENTIONED[args.lang]).lower()
            o = norm(str(q[9])).lower() if q[4] != -1 else norm(NOT_MENTIONED[args.lang]).lower()
            g.add((t, a, o, q[6] if q[6] in ("pos", "neg") else "other"))
        pset = {tuple(norm(NOT_MENTIONED[args.lang]).lower() if x in nm else x for x in k[:3]) + (k[3],)
                for k in text_quads.get(doc_id, set())}
        tp += len(g & pset); fp += len(pset - g); fn += len(g - pset)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-12)
    print(f"Quadruple (text-level, incl. 'Not mentioned')\tP={p*100:.2f}\tR={r*100:.2f}\tF1={f*100:.2f}")

    p = nod["tp"] / max(nod["tp"] + nod["fp"], 1)
    r = nod["tp"] / max(nod["tp"] + nod["fn"], 1)
    f = 2 * p * r / max(p + r, 1e-12)
    print(f"Non-opinion detection\tP={p*100:.2f}\tR={r*100:.2f}\tF1={f*100:.2f}")
    print("tasks in pred file:", sorted(has_task))
    print("elements that could not be located in dialogue (per task):", dict(miss))


if __name__ == "__main__":
    main()
