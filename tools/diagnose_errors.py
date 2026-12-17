# -*- coding: utf-8 -*-
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = r"d:\AppData\Antigravity\论文复现"
sys.path.insert(0, os.path.join(ROOT, "TaCoMoE", "tools"))
import build_data as bd
import evaluate as ev


def norm_txt(s, lang="en"):
    s = bd.clean_text(s, lang)
    return ev.norm(s).lower()


def check_chain_coverage(lang="en"):
    print(f"=== 1. Input Reply-Chain Coverage ({lang}) ===")
    for split in ("train", "valid", "test"):
        path = os.path.join(ROOT, "DiaASQ", "data", "dataset", f"jsons_{lang}", f"{split}.json")
        data = json.load(open(path, encoding="utf-8"))
        total_q = 0
        out_chain_q = 0
        recovered_by_prev2 = 0
        recovered_by_siblings = 0
        for dia in data:
            sid = bd.token_sent_ids(dia)
            replies = dia["replies"]
            for q in dia["triplets"]:
                ts, te, as_, ae, os_, oe, pol, tt, at, ot = q
                anchor = os_ if os_ != -1 else (ts if ts != -1 else as_)
                if anchor == -1 or pol == -1 or pol is None:
                    continue
                total_q += 1
                u = sid[anchor]
                chain = set(bd.reply_chain(replies, u))
                elem_utts = {sid[x] for x in (ts, as_, os_) if x != -1}
                if not elem_utts.issubset(chain):
                    out_chain_q += 1
                    prev2 = chain | {max(0, u - 1), max(0, u - 2)}
                    sibs = set(chain)
                    for idx_u in range(u + 1):
                        if replies[idx_u] in chain or idx_u in (u - 1, u - 2):
                            sibs.add(idx_u)
                    if elem_utts.issubset(prev2):
                        recovered_by_prev2 += 1
                    if elem_utts.issubset(sibs):
                        recovered_by_siblings += 1
        pct = 100.0 * out_chain_q / max(1, total_q)
        print(f"  [{split:5s}] total_quads={total_q:4d} | outside_reply_chain={out_chain_q:3d} ({pct:5.2f}%) "
              f"| recovered_by_prev2={recovered_by_prev2:3d} | recovered_by_sib+prev2={recovered_by_siblings:3d}")


def analyze_real_predictions():
    print("\n=== 2. Real 2-Epoch Prediction Error Breakdown (EN test) ===")
    gold_path = os.path.join(ROOT, "DiaASQ", "data", "dataset", "jsons_en", "test.json")
    pred_path = os.path.join(ROOT, "cloud_backup", "TaCoMoE", "results", "qwen2_en_final", "test_predictions.json")
    gold_data = json.load(open(gold_path, encoding="utf-8"))
    gold_by_id = {d["doc_id"]: d for d in gold_data}
    preds = ev.load_jsonl(pred_path)

    quad_preds_by_doc = defaultdict(list)
    for r in preds:
        if r["task_dataset"] == "quadruples":
            quad_preds_by_doc[r["doc_id"]].append(r)

    total_gold_span = 0
    total_pred_span = 0
    tp_span = 0

    total_gold_text = 0
    total_pred_text_raw = 0
    tp_text_raw = 0
    dropped_unmapped_preds = 0

    fn_reasons = Counter()
    fp_reasons = Counter()
    span_mismatch_examples = []

    non_op_set = {ev.norm(bd.NON_OPINION["en"]).lower(), ev.norm(bd.NON_OPINION["zh"])}

    for doc_id, dia in gold_by_id.items():
        tokens = " ".join(dia["sentences"]).split()
        sid = bd.token_sent_ids(dia)
        nm_norm = norm_txt(bd.NOT_MENTIONED["en"], "en")

        gold_spans = set()
        gold_triplets_only = set()
        gold_texts = set()
        gold_info = []
        gold_utts_with_quad = set()

        for q in dia["triplets"]:
            ts, te, as_, ae, os_, oe, pol, tt, at, ot = q
            if any(w == -1 for w in (ts, te, as_, ae, os_, oe)) or pol == -1 or pol is None:
                continue
            anchor = os_
            pol_std = bd.pol_key(pol)
            u = sid[anchor]
            gold_utts_with_quad.add(u)
            g_span = (ts, te, as_, ae, os_, oe, pol_std)
            t_norm = norm_txt(tt) if ts != -1 else nm_norm
            a_norm = norm_txt(at) if as_ != -1 else nm_norm
            o_norm = norm_txt(ot) if os_ != -1 else nm_norm
            g_txt = (t_norm, a_norm, o_norm, pol_std)

            gold_spans.add(g_span)
            gold_triplets_only.add((ts, te, as_, ae, os_, oe))
            gold_texts.add(g_txt)
            chain = set(bd.reply_chain(dia["replies"], u))
            in_chain = all((x == -1 or sid[x] in chain) for x in (ts, as_, os_))
            gold_info.append({
                "u": u, "span": g_span, "triplet": (ts, te, as_, ae, os_, oe),
                "txt": g_txt, "raw_txt": (tt, at, ot, pol_std), "in_chain": in_chain
            })

        pred_spans = set()
        pred_triplets_only = set()
        pred_texts_raw = set()
        pred_utts_said_nonop = set()
        pred_by_utt = defaultdict(list)

        for r in quad_preds_by_doc.get(doc_id, []):
            u = r["utt_id"]
            text = r["target"]
            items = ev.parse_items(text, 4)
            pred_non = ev.norm(text).lower() in non_op_set or not items
            if pred_non:
                pred_utts_said_nonop.add(u)
            order = ev.search_order(dia, u)
            own = [u]
            for t, a, o, p in items:
                p_std = ev.pol_from_text(p)
                t_n = nm_norm if ev.is_missing(t, "en") else norm_txt(t)
                a_n = nm_norm if ev.is_missing(a, "en") else norm_txt(a)
                o_n = nm_norm if ev.is_missing(o, "en") else norm_txt(o)
                if ev.is_missing(t, "en") or ev.is_missing(a, "en") or ev.is_missing(o, "en"):
                    continue
                pred_texts_raw.add((t_n, a_n, o_n, p_std))

                so = ev.find_span(o, own + order, tokens, sid)
                if so is None:
                    dropped_unmapped_preds += 1
                    fp_reasons["0_unmapped_opinion_dropped"] += 1
                    continue
                anchor = so[0]
                sa = ev.nearest_span(a, dia, u, anchor, tokens, sid)
                if sa is not None and sa[0] != -1:
                    anchor = sa[0] if anchor is None else anchor
                st = ev.nearest_span(t, dia, u, anchor, tokens, sid)
                if sa is None or st is None:
                    dropped_unmapped_preds += 1
                    fp_reasons["0_unmapped_target_or_aspect_dropped"] += 1
                    continue
                sp_tuple = (*st, *sa, *so, p_std)
                pred_spans.add(sp_tuple)
                pred_triplets_only.add((*st, *sa, *so))
                pred_by_utt[u].append({
                    "span": sp_tuple, "triplet": (*st, *sa, *so),
                    "txt": (t_n, a_n, o_n, p_std), "raw": (t, a, o, p_std)
                })

        total_gold_span += len(gold_spans)
        total_pred_span += len(pred_spans)
        tp_span += len(gold_spans & pred_spans)

        total_gold_text += len(gold_texts)
        total_pred_text_raw += len(pred_texts_raw)
        tp_text_raw += len(gold_texts & pred_texts_raw)

        for g in gold_info:
            if g["span"] in pred_spans:
                continue
            u = g["u"]
            if g["txt"] in pred_texts_raw:
                fn_reasons["1_exact_text_right_but_span_wrong_or_dropped"] += 1
                if len(span_mismatch_examples) < 5:
                    span_mismatch_examples.append((doc_id, u, g["raw_txt"], g["span"]))
            elif g["triplet"] in pred_triplets_only:
                fn_reasons["2_triplet_span_right_only_polarity_wrong"] += 1
            elif not g["in_chain"]:
                fn_reasons["3_gold_element_outside_input_reply_chain"] += 1
            elif u in pred_utts_said_nonop:
                fn_reasons["4_model_predicted_non_opinion_on_opinion_utt"] += 1
            else:
                u_preds = pred_by_utt.get(u, [])
                if not u_preds:
                    fn_reasons["5_other_utt_missed_quad_among_multi_quads"] += 1
                else:
                    gt, ga, go, gp = g["txt"]
                    ta_match = any(p["txt"][0] == gt and p["txt"][1] == ga for p in u_preds)
                    o_overlap = any((go in p["txt"][2] or p["txt"][2] in go) and p["txt"][2] != "" for p in u_preds)
                    if ta_match and o_overlap:
                        fn_reasons["6_T_A_right_opinion_boundary_partial_overlap"] += 1
                    elif ta_match:
                        fn_reasons["7_T_A_right_opinion_completely_different"] += 1
                    elif o_overlap:
                        fn_reasons["8_opinion_overlap_but_wrong_Target_or_Aspect_binding"] += 1
                    else:
                        fn_reasons["9_completely_wrong_extraction_on_active_utt"] += 1

        for u, plist in pred_by_utt.items():
            for p in plist:
                if p["span"] in gold_spans:
                    continue
                if u not in gold_utts_with_quad:
                    fp_reasons["1_hallucinated_quad_on_non_opinion_utt (NOD_FN)"] += 1
                elif p["txt"] in gold_texts:
                    fp_reasons["2_text_right_but_wrong_span_position"] += 1
                elif p["triplet"] in gold_triplets_only:
                    fp_reasons["3_triplet_right_polarity_wrong"] += 1
                else:
                    fp_reasons["4_wrong_boundary_or_wrong_cross_utt_binding_on_opinion_utt"] += 1

    def prf(tp, fp_tot, fn_tot):
        p = 100.0 * tp / max(1, fp_tot)
        r = 100.0 * tp / max(1, fn_tot)
        f = 2 * p * r / max(1e-9, p + r)
        return p, r, f

    ps, rs, fs = prf(tp_span, total_pred_span, total_gold_span)
    pt, rt, ft = prf(tp_text_raw, total_pred_text_raw, total_gold_text)
    print(f"  [Span-level Quad (Official)] TP={tp_span} Pred={total_pred_span} Gold={total_gold_span} -> P={ps:.2f} R={rs:.2f} F1={fs:.2f}")
    print(f"  [Pure Text-level Quad]       TP={tp_text_raw} Pred={total_pred_text_raw} Gold={total_gold_text} -> P={pt:.2f} R={rt:.2f} F1={ft:.2f}")
    print(f"  [Unmapped predictions dropped before eval] = {dropped_unmapped_preds}")

    total_fn = total_gold_span - tp_span
    print(f"\n  --- False Negatives Breakdown (Total Missed Gold Quads = {total_fn}) ---")
    for k, v in sorted(fn_reasons.items()):
        print(f"    {k:55s}: {v:3d} ({100.0*v/max(1,total_fn):5.2f}%)")

    total_fp = sum(fp_reasons.values())
    print(f"\n  --- False Positives Breakdown (Total Wrong/Dropped Preds = {total_fp}) ---")
    for k, v in sorted(fp_reasons.items()):
        print(f"    {k:55s}: {v:3d} ({100.0*v/max(1,total_fp):5.2f}%)")

    if span_mismatch_examples:
        print("\n  Sample exact-text-right-but-span-wrong cases:")
        for ex in span_mismatch_examples:
            print("   ", ex)


if __name__ == "__main__":
    check_chain_coverage("en")
    check_chain_coverage("zh")
    analyze_real_predictions()
