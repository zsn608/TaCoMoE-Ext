# -*- coding: utf-8 -*-
"""
把 DiaASQ 原始数据转换为 TaCoMoE 需要的多任务指令数据（jsonl）。

论文对应关系：
  * 3.1 Dialogue Input Engineering
      - Graph-Centric Dialogue Structuring (GCDS): 把回复结构写成 code-like 的 Graph[...]{entity_list, triple_list}
      - 任务集合: reply / targets / aspects / opinions / target-aspect / target-opinion / aspect-opinion / quadruples
        (与仓库 data/task_dataset.json 的 8 个 task 名完全一致)
      - 元素任务 E: 输入 = 对话 + 结构化回复文本;  回复任务 R: 输入 = 对话, 输出 = 结构化回复文本
      - Non-opinion Detection (NOD): 四元组任务中, 不含四元组的语句输出 'statement-non-opinion'
  * 逐语句（utterance-level）构造样本, 上下文 = 从 <root> 到当前语句的回复链（见论文 Figure 1 / Figure 8）

注意：论文没有公开训练指令的逐字模板，这里的模板依据论文 Figure 3 / Figure 8 复原，
      如果能从师兄那里拿到原始指令数据，请优先使用原始数据。

用法:
  python tools/build_data.py --src ../DiaASQ/data/dataset --lang en --out data/en/task
  消融:  --no_nod  --no_structure  --no_reply_task
"""
import argparse
import json
import os
from collections import Counter, OrderedDict

TASKS = ["reply", "targets", "aspects", "opinions", "quadruples",
         "target-aspect", "target-opinion", "aspect-opinion"]

NON_OPINION = {"en": "statement-non-opinion", "zh": "不含意见"}
NONE_ANS = {"en": "None", "zh": "无"}
NOT_MENTIONED = {"en": "Not mentioned", "zh": "未提及"}
POLARITY = {
    "en": {"pos": "Positive", "neg": "Negative", "other": "Neutral"},
    "zh": {"pos": "积极", "neg": "消极", "other": "中性"},
}
HEAD = {
    "en": {"ctx": "###Context:", "struct": "###Replying structure:", "inp": "###Input:", "ans": "###Answer:"},
    "zh": {"ctx": "###上下文：", "struct": "###回复结构：", "inp": "###输入语句：", "ans": "###你的回答："},
}

# ---------------- 指令模板（依据论文 Figure 8 复原） ----------------
INSTR = {
    "en": {
        "quadruples": (
            "Now you are an expert in conversational sentiment quadruple extraction. Given a conversation that "
            "contains the input utterance and its context and the corresponding replying structure, you first need "
            "to understand the replying structure and extract all target-aspect-opinion triples, then identify the "
            "sentiment polarity associated with the opinion. Note that: 1) If the corresponding opinion of the target "
            "item cannot be found in the conversation, you should output 'statement-non-opinion'. 2) Each element "
            "must appear in the conversation. 3) You only need to identify the discussed quadruples from the input "
            "utterance. 4) If the corresponding aspect of the target item cannot be found in the conversation, you "
            "can use 'Not mentioned' as a substitute. 5) Formulate your output into (target, aspect, opinion, "
            "sentiment), ..., ensuring each element is clearly identified and the sentiment must be one of Positive, "
            "Neutral or Negative."),
        "quadruples_nonod": (
            "Now you are an expert in conversational sentiment quadruple extraction. Given a conversation that "
            "contains the input utterance and its context and the corresponding replying structure, you first need "
            "to understand the replying structure and extract all target-aspect-opinion triples, then identify the "
            "sentiment polarity associated with the opinion. Note that: 1) Each element must appear in the "
            "conversation. 2) You only need to identify the discussed quadruples from the input utterance. 3) If the "
            "corresponding aspect of the target item cannot be found in the conversation, you can use 'Not "
            "mentioned' as a substitute. 4) Formulate your output into (target, aspect, opinion, sentiment), ..., "
            "ensuring each element is clearly identified and the sentiment must be one of Positive, Neutral or "
            "Negative."),
        "targets": "Now you are an expert in conversational sentiment analysis. Given a conversation that contains the input utterance, its context and the corresponding replying structure, extract all targets (the discussed products or entities) mentioned in the input utterance. Formulate your output into (target), ... If there is no target, output 'None'.",
        "aspects": "Now you are an expert in conversational sentiment analysis. Given a conversation that contains the input utterance, its context and the corresponding replying structure, extract all aspects (attributes of the targets) mentioned in the input utterance. Formulate your output into (aspect), ... If there is no aspect, output 'None'.",
        "opinions": "Now you are an expert in conversational sentiment analysis. Given a conversation that contains the input utterance, its context and the corresponding replying structure, extract all opinion terms expressed in the input utterance. Formulate your output into (opinion), ... If there is no opinion, output 'None'.",
        "target-aspect": "Now you are an expert in conversational sentiment analysis. Given a conversation that contains the input utterance, its context and the corresponding replying structure, extract all (target, aspect) pairs whose aspect appears in the input utterance; the target may appear in the context. Formulate your output into (target, aspect), ... If there is no pair, output 'None'.",
        "target-opinion": "Now you are an expert in conversational sentiment analysis. Given a conversation that contains the input utterance, its context and the corresponding replying structure, extract all (target, opinion) pairs whose opinion appears in the input utterance; the target may appear in the context. Formulate your output into (target, opinion), ... If there is no pair, output 'None'.",
        "aspect-opinion": "Now you are an expert in conversational sentiment analysis. Given a conversation that contains the input utterance, its context and the corresponding replying structure, extract all (aspect, opinion) pairs whose opinion appears in the input utterance; the aspect may appear in the context. Formulate your output into (aspect, opinion), ... If there is no pair, output 'None'.",
        "reply": "Now you are an expert in dialogue structure analysis. Given a conversation in which each utterance is marked with an identifier such as <root>, <u1>, <u2>, analyze who each utterance replies to and describe the replying structure in the following code-like format: Graph[name=\"dialogue-replying-structure\"]{ entity_list = [...], triple_list = [(a -> b)[relation=\"reply\"], ...] }.",
    },
    "zh": {
        "quadruples": (
            "你现在是一位对话情感四元组提取的专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，你首先需要理解句间依赖关系"
            "并提取所有的目标-方面-意见三元组，然后识别与意见相关的情感极性最后组成四元组。请注意以下几点：1) 如果目标对应的意见在对话"
            "中找不到，你应当输出'不含意见'。2) 每个元素必须出现在对话中。3) 你只需要提取输入语句中的四元组并且情感必须是积极、中立或"
            "消极中的一个。4) 如果目标项的对应方面在对话中找不到，可以使用'未提及'作为替代。5) 将你的输出格式化为(目标, 方面, 意见, "
            "情感), ...，确保每个元素都被提取出来。"),
        "quadruples_nonod": (
            "你现在是一位对话情感四元组提取的专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，你首先需要理解句间依赖关系"
            "并提取所有的目标-方面-意见三元组，然后识别与意见相关的情感极性最后组成四元组。请注意以下几点：1) 每个元素必须出现在对话中。"
            "2) 你只需要提取输入语句中的四元组并且情感必须是积极、中立或消极中的一个。3) 如果目标项的对应方面在对话中找不到，可以使用"
            "'未提及'作为替代。4) 将你的输出格式化为(目标, 方面, 意见, 情感), ...，确保每个元素都被提取出来。"),
        "targets": "你现在是一位对话情感分析专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，请提取输入语句中提到的所有目标（被讨论的产品或实体）。将输出格式化为(目标), ...；如果没有，输出'无'。",
        "aspects": "你现在是一位对话情感分析专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，请提取输入语句中提到的所有方面（目标的属性）。将输出格式化为(方面), ...；如果没有，输出'无'。",
        "opinions": "你现在是一位对话情感分析专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，请提取输入语句中表达的所有意见词。将输出格式化为(意见), ...；如果没有，输出'无'。",
        "target-aspect": "你现在是一位对话情感分析专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，请提取方面出现在输入语句中的所有(目标, 方面)对，目标可以出现在上下文中。将输出格式化为(目标, 方面), ...；如果没有，输出'无'。",
        "target-opinion": "你现在是一位对话情感分析专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，请提取意见出现在输入语句中的所有(目标, 意见)对，目标可以出现在上下文中。将输出格式化为(目标, 意见), ...；如果没有，输出'无'。",
        "aspect-opinion": "你现在是一位对话情感分析专家。给定一段包含上下文以及输入语句的对话以及对应的回复结构，请提取意见出现在输入语句中的所有(方面, 意见)对，方面可以出现在上下文中。将输出格式化为(方面, 意见), ...；如果没有，输出'无'。",
        "reply": "你现在是一位对话结构分析专家。给定一段对话，每条语句都带有<root>、<u1>、<u2>等标识，请分析每条语句回复的是哪条语句，并按如下代码格式描述回复结构：Graph[name=\"dialogue-replying-structure\"]{ entity_list = [...], triple_list = [(a -> b)[relation=\"reply\"], ...] }。",
    },
}


# ---------------- 对话结构工具 ----------------
def utt_tag(i):
    return "<root>" if i == 0 else f"<u{i}>"


def reply_chain(replies, i):
    """从 root 到 i 的回复链（含 i），按对话顺序。"""
    chain = [i]
    seen = {i}
    while replies[chain[-1]] != -1:
        p = replies[chain[-1]]
        if p in seen or p < 0:
            break
        chain.append(p)
        seen.add(p)
    return chain[::-1]


def utt_line(i, dia, lang):
    spk = dia["speakers"][i]
    sent = dia["sentences"][i]
    if lang == "zh":
        sent = sent.replace(" ", "")  # 中文原始数据是逐字空格分开的
        return f"{utt_tag(i)}说话人{spk}：{sent}"
    return f"{utt_tag(i)}speaker{spk}: {sent}"


def graph_code(nodes, replies):
    """GCDS: 把回复关系写成 code-like 文本（论文 Figure 3）。"""
    ent = ", ".join(f"'{utt_tag(n)}'" for n in nodes)
    triples = []
    for n in nodes:
        p = replies[n]
        tgt = utt_tag(n) if p == -1 else utt_tag(p)  # root 指向自身，与 Figure 3 一致
        triples.append(f"('{utt_tag(n)}' -> '{tgt}')[relation=\"reply\"]")
    return ('Graph[name="dialogue-replying-structure"]{\n'
            f"    entity_list = [{ent}],\n"
            f"    triple_list = [{', '.join(triples)}]\n"
            "}")


def token_sent_ids(dia):
    ids = []
    for i, s in enumerate(dia["sentences"]):
        ids += [i] * len(s.split())
    return ids


def pol_key(p):
    return p if p in ("pos", "neg") else "other"


def fmt_items(items, lang):
    if not items:
        return NONE_ANS[lang]
    return ", ".join("(" + ", ".join(x) + ")" for x in items)


def dedup(seq):
    return list(OrderedDict.fromkeys(seq))


def clean_text(t, lang):
    t = str(t).strip()
    return t.replace(" ", "") if lang == "zh" else t


# ---------------- 逐语句标注 ----------------
def annotate_dialogue(dia, lang, stats):
    sid = token_sent_ids(dia)
    n = len(dia["sentences"])
    nm = NOT_MENTIONED[lang]
    per = {k: [[] for _ in range(n)] for k in
           ["targets", "aspects", "opinions", "quadruples", "target-aspect", "target-opinion", "aspect-opinion"]}

    for s, e, txt in dia["targets"]:
        per["targets"][sid[s]].append((clean_text(txt, lang),))
    for s, e, txt in dia["aspects"]:
        per["aspects"][sid[s]].append((clean_text(txt, lang),))
    for item in dia["opinions"]:
        s, txt = item[0], item[2]
        per["opinions"][sid[s]].append((clean_text(txt, lang),))

    for q in dia["triplets"]:
        ts, te, as_, ae, os_, oe, pol, tt, at, ot = q
        t_txt = clean_text(tt, lang) if ts != -1 else nm
        a_txt = clean_text(at, lang) if as_ != -1 else nm
        o_txt = clean_text(ot, lang) if os_ != -1 else nm
        # 四元组归属到意见所在语句（没有意见则归属目标/方面所在语句）
        anchor = os_ if os_ != -1 else (ts if ts != -1 else as_)
        if anchor == -1 or pol == -1 or pol is None:
            stats["skip_quad"] += 1
            continue
        u = sid[anchor]
        chain = set(reply_chain(dia["replies"], u))
        for x in (ts, as_, os_):
            if x != -1 and sid[x] not in chain:
                stats["elem_outside_chain"] += 1
        stats["quad"] += 1
        per["quadruples"][u].append((t_txt, a_txt, o_txt, POLARITY[lang][pol_key(pol)]))
        if ts != -1 and as_ != -1:
            per["target-aspect"][sid[as_]].append((t_txt, a_txt))
        if ts != -1 and os_ != -1:
            per["target-opinion"][sid[os_]].append((t_txt, o_txt))
        if as_ != -1 and os_ != -1:
            per["aspect-opinion"][sid[os_]].append((a_txt, o_txt))

    for k in per:
        per[k] = [dedup(x) for x in per[k]]
    return per


def build_prompt(task, dia, u, lang, args):
    H = HEAD[lang]
    chain = reply_chain(dia["replies"], u)
    ctx = "\n".join(utt_line(i, dia, lang) for i in chain)
    if task == "reply":
        return f"{INSTR[lang]['reply']}\n{H['ctx']}\n{ctx}\n{H['ans']}"
    key = task
    if task == "quadruples" and args.no_nod:
        key = "quadruples_nonod"
    parts = [INSTR[lang][key], H["ctx"], ctx]
    if not args.no_structure:
        parts += [H["struct"], graph_code(chain, dia["replies"])]
    parts += [H["inp"], utt_line(u, dia, lang), H["ans"]]
    return "\n".join(parts)


def convert_split(data, lang, args, split, stats):
    rows = []
    tasks = [t for t in TASKS if not (args.no_reply_task and t == "reply")]
    for dia in data:
        per = annotate_dialogue(dia, lang, stats)
        for u in range(len(dia["sentences"])):
            for task in tasks:
                if task == "reply":
                    chain = reply_chain(dia["replies"], u)
                    if len(chain) < 2:  # 只有 root 自己时回复结构没有信息量
                        continue
                    target = graph_code(chain, dia["replies"])
                elif task == "quadruples":
                    quads = per["quadruples"][u]
                    if quads:
                        target = fmt_items(quads, lang)
                        stats["utt_with_opinion"] += 1
                    else:
                        stats["utt_non_opinion"] += 1
                        if args.no_nod and split == "train":
                            continue  # w/o NOD：训练时忽略不含意见的语句
                        target = NON_OPINION[lang]
                else:
                    target = fmt_items(per[task][u], lang)
                rows.append({
                    "input": build_prompt(task, dia, u, lang, args),
                    "target": target,
                    "task_dataset": task,
                    "doc_id": dia["doc_id"],
                    "utt_id": u,
                })
    return rows


def dump(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../DiaASQ/data/dataset")
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_nod", action="store_true", help="消融: w/o NOD")
    ap.add_argument("--no_structure", action="store_true", help="消融: 输入中不放结构化回复文本 (w/o Structure)")
    ap.add_argument("--no_reply_task", action="store_true", help="消融: 去掉回复分析任务 (w/o T_Reply)")
    args = ap.parse_args()
    out = args.out or f"data/{args.lang}/task"
    os.makedirs(out, exist_ok=True)

    for split, fname in [("train", "train.json"), ("valid", "valid.json"), ("test", "test.json")]:
        data = json.load(open(os.path.join(args.src, f"jsons_{args.lang}", fname), encoding="utf-8"))
        stats = Counter()
        rows = convert_split(data, args.lang, args, split, stats)
        if split == "test":
            dump(rows, os.path.join(out, "test_all.json"))           # 全部任务（可做 oracle 自检 / 元素级评测）
            dump([r for r in rows if r["task_dataset"] == "quadruples"], os.path.join(out, "test.json"))  # 主任务预测用
        else:
            dump(rows, os.path.join(out, fname))
        tc = Counter(r["task_dataset"] for r in rows)
        print(f"[{args.lang}/{split}] dialogues={len(data)} samples={len(rows)} tasks={dict(tc)}")
        print(f"    quads={stats['quad']} skipped_quads={stats['skip_quad']} "
              f"elements_outside_reply_chain={stats['elem_outside_chain']} "
              f"utt_with_opinion={stats['utt_with_opinion']} utt_non_opinion={stats['utt_non_opinion']}")
    print("saved to", out)


if __name__ == "__main__":
    main()
