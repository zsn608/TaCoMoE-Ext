# -*- coding: utf-8 -*-
"""
审计英文开发集 (valid) 748 条贪心解码预测结果，严格区分：
  1. 跨句/同句对象或属性词本身绑错 (Object/Aspect Misbinding)
  2. 四个词文本全对，仅重复词位置还原到了另一处 (Span Disambiguation Error)
  3. 有观点句漏抽（误判为 statement-non-opinion 或多四元组漏抽）
  4. 无观点闲聊句强行抽出四元组 (Hallucination on Non-opinion)
  5. Target + Aspect 对，仅 Opinion 词边界差一两个词
  6. 三元组位置全对，仅情感极性判错

并导出前 30 条带完整对话上下文、回复指针、金标、模型原始回答、还原位置的错例 Markdown 报告。
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_data as bd
import evaluate as ev


def norm_t(s, lang="en"):
    return ev.norm(bd.clean_text(s, lang)).lower()


def fmt_utt_tree(dia):
    sid = bd.token_sent_ids(dia)
    lines = []
    for i, s in enumerate(dia["sentences"]):
        idx = [k for k, x in enumerate(sid) if x == i]
        lo, hi = (idx[0], idx[-1] + 1) if idx else (0, 0)
        tag = "<root>" if i == 0 else f"<u{i}>"
        p = dia["replies"][i]
        ptag = "NONE" if p == -1 else ("<root>" if p == 0 else f"<u{p}>")
        lines.append(f"  - `{tag}` `[tok {lo}:{hi})` (replies to `{ptag}`, spk={dia['speakers'][i]}): {s}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_pred", required=True, help="748 条 test_predictions.json")
    ap.add_argument("--mapped_pred", required=True, help="valid_pred_diaasq.json")
    ap.add_argument("--gold", default="../DiaASQ/data/dataset/jsons_en/valid.json")
    ap.add_argument("--out_md", required=True, help="输出的错例审计 Markdown 路径")
    ap.add_argument("--num_cases", type=int, default=30)
    args = ap.parse_args()

    gold_list = json.load(open(args.gold, encoding="utf-8"))
    gold_by_id = {d["doc_id"]: d for d in gold_list}
    mapped_by_id = {d["doc_id"]: d for d in json.load(open(args.mapped_pred, encoding="utf-8"))}
    raw_rows = ev.load_jsonl(args.raw_pred)
    raw_by_doc_utt = {(r["doc_id"], r["utt_id"]): r["target"] for r in raw_rows}

    non_op_set = {ev.norm(bd.NON_OPINION["en"]).lower(), ev.norm(bd.NON_OPINION["zh"])}

    fn_counts = Counter()
    fp_counts = Counter()
    error_records = []

    total_gold = total_pred = total_tp = 0

    for dia in gold_list:
        did = dia["doc_id"]
        sid = bd.token_sent_ids(dia)
        replies = dia["replies"]

        # 官方显式四元组金标 (过滤含 -1 的隐式项，与 DiaASQ/src/run_eval.py 第 97 行严格一致)
        gold_quads = []
        gold_span_set = set()
        gold_triplet_set = set()
        gold_text_set = set()
        gold_utts = set()

        for q in dia["triplets"]:
            ts, te, as_, ae, os_, oe, pol, tt, at, ot = q
            if any(w == -1 for w in (ts, te, as_, ae, os_, oe)) or pol == -1 or pol is None:
                continue
            p_std = bd.pol_key(pol)
            u = sid[os_]
            gold_utts.add(u)
            sp = (ts, te, as_, ae, os_, oe, p_std)
            tx = (norm_t(tt), norm_t(at), norm_t(ot), p_std)
            is_inter = not (sid[ts] == sid[as_] == sid[os_])
            chain = set(bd.reply_chain(replies, u))
            in_chain = all(sid[x] in chain for x in (ts, as_, os_))
            gold_span_set.add(sp)
            gold_triplet_set.add((ts, te, as_, ae, os_, oe))
            gold_text_set.add(tx)
            gold_quads.append({
                "u": u, "span": sp, "triplet": (ts, te, as_, ae, os_, oe),
                "txt": tx, "raw": (tt, at, ot, p_std), "is_inter": is_inter, "in_chain": in_chain
            })

        # 还原后的模型显式四元组预测
        mp = mapped_by_id.get(did, {"triplets": []})
        pred_quads = []
        pred_span_set = set()
        pred_triplet_set = set()
        pred_text_set = set()
        pred_by_utt = defaultdict(list)

        for q in mp["triplets"]:
            ts, te, as_, ae, os_, oe, pol, tt, at, ot = q
            if any(w == -1 for w in (ts, te, as_, ae, os_, oe)):
                continue
            p_std = bd.pol_key(pol)
            u = sid[os_]
            sp = (ts, te, as_, ae, os_, oe, p_std)
            tx = (norm_t(tt), norm_t(at), norm_t(ot), p_std)
            pred_span_set.add(sp)
            pred_triplet_set.add((ts, te, as_, ae, os_, oe))
            pred_text_set.add(tx)
            item = {"u": u, "span": sp, "triplet": (ts, te, as_, ae, os_, oe), "txt": tx, "raw": (tt, at, ot, p_std)}
            pred_quads.append(item)
            pred_by_utt[u].append(item)

        # 同时收集模型原始生成的文本四元组（包括未能映射到 span 的）
        raw_text_set = set()
        for u in range(len(dia["sentences"])):
            raw_ans = raw_by_doc_utt.get((did, u), "")
            for t, a, o, p in ev.parse_items(raw_ans, 4):
                if ev.is_missing(t, "en") or ev.is_missing(a, "en") or ev.is_missing(o, "en"):
                    continue
                raw_text_set.add((norm_t(t), norm_t(a), norm_t(o), ev.pol_from_text(p)))

        total_gold += len(gold_span_set)
        total_pred += len(pred_span_set)
        total_tp += len(gold_span_set & pred_span_set)

        # 逐条分类漏召回金标 (FN)
        for g in gold_quads:
            if g["span"] in pred_span_set:
                continue
            u = g["u"]
            raw_ans = raw_by_doc_utt.get((did, u), "")
            said_nonop = ev.norm(raw_ans).lower() in non_op_set or not ev.parse_items(raw_ans, 4)
            u_preds = pred_by_utt.get(u, [])
            gt, ga, go, gp = g["txt"]

            if g["txt"] in pred_text_set or g["txt"] in raw_text_set:
                cat = "A_词全对但位置还原到另一处"
            elif g["triplet"] in pred_triplet_set:
                cat = "B_三元组位置全对仅极性判错"
            elif not g["in_chain"]:
                cat = "C_金标元素在直系回复链之外"
            elif said_nonop:
                cat = "D_有观点句被判为non-opinion拒识"
            else:
                ta_ok = any(p["txt"][0] == gt and p["txt"][1] == ga for p in u_preds)
                o_ov = any((go in p["txt"][2] or p["txt"][2] in go) and p["txt"][2] != "" for p in u_preds)
                t_wrong_o_ov = any(
                    (go in p["txt"][2] or p["txt"][2] in go) and p["txt"][0] != gt for p in u_preds
                )
                a_wrong_o_ov = any(
                    (go in p["txt"][2] or p["txt"][2] in go) and p["txt"][0] == gt and p["txt"][1] != ga for p in u_preds
                )
                if ta_ok and o_ov:
                    cat = "E_对象与属性对但观点词边界偏移"
                elif t_wrong_o_ov:
                    cat = "F1_观点找到但评价对象(Target)绑错"
                elif a_wrong_o_ov:
                    cat = "F2_观点与对象对但评价属性(Aspect)绑错"
                elif not u_preds:
                    cat = "G_一句多四元组漏抽或跨句归属偏移"
                else:
                    cat = "H_该句抽出了其他不重合四元组"

            scope_tag = "跨句(Inter)" if g["is_inter"] else "句内(Intra)"
            fn_counts[f"{cat} [{scope_tag}]"] += 1
            fn_counts[f"TOTAL::{cat}"] += 1

            error_records.append({
                "doc_id": did,
                "u": u,
                "type": "FN",
                "scope": scope_tag,
                "category": cat,
                "gold": g,
                "raw_ans": raw_ans,
                "mapped_utt_preds": u_preds,
                "dia": dia,
            })

        # 统计误报 (FP)
        for p in pred_quads:
            if p["span"] in gold_span_set:
                continue
            u = p["u"]
            if u not in gold_utts:
                fp_counts["FP1_无观点句强行抽出四元组(NOD误报)"] += 1
                if sum(1 for r in error_records if r["type"] == "FP") < 6:
                    error_records.append({
                        "doc_id": did,
                        "u": u,
                        "type": "FP",
                        "scope": "无观点句误抽",
                        "category": "FP1_无观点句强行抽出四元组",
                        "gold": None,
                        "raw_ans": raw_by_doc_utt.get((did, u), ""),
                        "mapped_utt_preds": pred_by_utt.get(u, []),
                        "dia": dia,
                    })
            elif p["txt"] in gold_text_set:
                fp_counts["FP2_词全对但位置配错产生的配对FP"] += 1
            elif p["triplet"] in gold_triplet_set:
                fp_counts["FP3_三元组对仅极性错产生的配对FP"] += 1
            else:
                fp_counts["FP4_有观点句上的错绑或边界偏差FP"] += 1

    prec = 100.0 * total_tp / max(1, total_pred)
    rec = 100.0 * total_tp / max(1, total_gold)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    # 挑选 30 条代表性错例（覆盖跨句与句内，按核心错误类别均衡抽样，不人为挑好看的）
    priority_order = [
        "F1_观点找到但评价对象(Target)绑错",
        "F2_观点与对象对但评价属性(Aspect)绑错",
        "A_词全对但位置还原到另一处",
        "D_有观点句被判为non-opinion拒识",
        "E_对象与属性对但观点词边界偏移",
        "G_一句多四元组漏抽或跨句归属偏移",
        "FP1_无观点句强行抽出四元组",
        "H_该句抽出了其他不重合四元组",
        "B_三元组位置全对仅极性判错",
    ]
    by_cat = defaultdict(list)
    for rec_item in error_records:
        by_cat[rec_item["category"]].append(rec_item)

    selected = []
    # 先按轮询确保每类都有覆盖，且优先包含跨句样本与句内样本
    quotas = {
        "F1_观点找到但评价对象(Target)绑错": 8,
        "F2_观点与对象对但评价属性(Aspect)绑错": 4,
        "A_词全对但位置还原到另一处": 4,
        "D_有观点句被判为non-opinion拒识": 4,
        "E_对象与属性对但观点词边界偏移": 4,
        "FP1_无观点句强行抽出四元组": 3,
        "G_一句多四元组漏抽或跨句归属偏移": 3,
    }
    used_ids = set()
    for cat in priority_order:
        q_lim = quotas.get(cat, 2)
        cands = sorted(by_cat[cat], key=lambda x: (0 if "Inter" in x["scope"] else 1, x["doc_id"], x["u"]))
        for c in cands[:q_lim]:
            if len(selected) < args.num_cases:
                selected.append(c)
                used_ids.add(id(c))
    for rec_item in error_records:
        if len(selected) >= args.num_cases:
            break
        if id(rec_item) not in used_ids:
            selected.append(rec_item)
            used_ids.add(id(rec_item))

    lines = []
    lines.append("# 英文开发集 (`valid_quad`, 748 条, 贪心解码) 基线与 30 条错例审计报告\n")
    lines.append(f"- **显式四元组核对口径**（与 `DiaASQ/src/run_eval.py` 完全一致）：`TP={total_tp}`, `Pred={total_pred}`, `Gold={total_gold}` -> **`P={prec:.2f}% / R={rec:.2f}% / Micro Quad F1={f1:.2f}%`**\n")
    total_fn = total_gold - total_tp
    lines.append(f"## 一、全部漏召回金标 (`FN = {total_fn}` 条) 错因定量分布\n")
    lines.append("| 错因类别 | 总条数 | 占全部 FN 比例 | 其中跨句 (Inter) | 其中句内 (Intra) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    cats_all = sorted({k.split("::")[1] for k in fn_counts if k.startswith("TOTAL::")})
    for c in cats_all:
        tot_c = fn_counts[f"TOTAL::{c}"]
        inter_c = fn_counts[f"{c} [跨句(Inter)]"]
        intra_c = fn_counts[f"{c} [句内(Intra)]"]
        lines.append(f"| `{c}` | **{tot_c}** | {100.0*tot_c/max(1,total_fn):.2f}% | {inter_c} | {intra_c} |")

    lines.append(f"\n## 二、全部误报预测 (`FP = {total_pred - total_tp}` 条) 分布\n")
    lines.append("| 误报类别 | 条数 | 占全部 FP 比例 |")
    lines.append("| :--- | :---: | :---: |")
    tot_fp = max(1, total_pred - total_tp)
    for k, v in sorted(fp_counts.items()):
        lines.append(f"| `{k}` | **{v}** | {100.0*v/tot_fp:.2f}% |")

    lines.append(f"\n---\n\n## 三、{len(selected)} 条代表性错例逐条记录（含对话原文、金标、模型原始回答、还原位置）\n")
    for idx, item in enumerate(selected, 1):
        did = item["doc_id"]
        u = item["u"]
        utag = "<root>" if u == 0 else f"<u{u}>"
        lines.append(f"### 错例 {idx:02d} | `doc_id={did}` | 当前话语 `{utag}` (`utt_id={u}`) | `{item['scope']}` | `{item['category']}`")
        lines.append("- **原对话与回复关系**：")
        lines.append(fmt_utt_tree(item["dia"]))
        if item["gold"] is not None:
            g = item["gold"]
            lines.append(f"- **金标四元组**：`{g['raw']}` -> 原文位置 `T[{g['span'][0]}:{g['span'][1]}), A[{g['span'][2]}:{g['span'][3]}), O[{g['span'][4]}:{g['span'][5]}), pol={g['span'][6]}`")
        else:
            lines.append("- **金标**：该句无显式四元组（应判为无观点句）")
        lines.append(f"- **模型原始生成文本**：`{item['raw_ans']}`")
        if item["mapped_utt_preds"]:
            mp_strs = [
                f"`{p['raw']}` -> `T[{p['span'][0]}:{p['span'][1]}), A[{p['span'][2]}:{p['span'][3]}), O[{p['span'][4]}:{p['span'][5]}), pol={p['span'][6]}`"
                for p in item["mapped_utt_preds"]
            ]
            lines.append("- **脚本最终选中的位置**：" + " ； ".join(mp_strs))
        else:
            lines.append("- **脚本最终选中的位置**：`无有效显式四元组落在该句`")
        lines.append("")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Audit saved to {args.out_md} (FN={total_fn}, FP={total_pred - total_tp}, F1={f1:.2f}%)")


if __name__ == "__main__":
    main()
