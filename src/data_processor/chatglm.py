# -*- encoding: utf-8 -*-
"""
ChatGLM 系列模型（ChatGLM / ChatGLM2 / ChatGLM3）的数据预处理模块。

将多任务对话样本整理为适用于 ChatGLM 微调（chatglm1_train）和生成评测（chatglm1_eval）的
token ID 序列与监督标签，并在开启多任务模式时附加 task_id。
"""
import json
import sys


class chatglm1_train(object):
    """ChatGLM 训练阶段数据处理器：将提示词与目标答案拼接为自回归训练序列，并屏蔽提示词部分的损失。"""

    def __init__(self, data_args, model_args, prompt_column,
                response_column, history_column, prefix, tokenizer,
                task=False, department=False) -> None:
        self.data_args = data_args
        self.model_args = model_args
        # prompt_column / response_column / history_column 对应数据集中的字段名
        self.prompt_column = prompt_column
        self.response_column = response_column
        self.history_column = history_column
        self.prefix = prefix
        self.tokenizer = tokenizer
        # task=True 时读取任务名称到整数 ID 的映射，供 MoE 任务路由门控使用
        self.task = task
        self.department = department

    def __call__(self, examples):
        # 单条训练样本的最大总长度预算（输入 + 输出）
        max_seq_length = self.data_args.max_source_length + self.data_args.max_target_length
        model_inputs = {
            "input_ids": [],
            "labels": [],
        }

        if self.task:
            model_inputs["task_id"] = []
            # 将任务字符串（如 quadruples / reply 等）映射为整数 task_id
            task_dict = json.load(open("data/task_dataset.json", "r"))
            task_dict = task_dict["str2id"]

        for i in range(len(examples[self.prompt_column])):
            # 仅保留输入和目标答案都非空的样本
            if examples[self.prompt_column][i] and examples[self.response_column][i]:
                query, answer = examples[self.prompt_column][i], examples[self.response_column][i]

                # 若存在多轮对话历史列，则按 ChatGLM 的 [Round idx] 模板拼接历史问答
                if self.history_column is None:
                    prompt = query
                else:
                    prompt = ""
                    history = examples[self.history_column][i]
                    for turn_idx, (old_query, response) in enumerate(history):
                        prompt += "[Round {}]\n问：{}\n答：{}\n".format(turn_idx, old_query, response)
                    prompt += "[Round {}]\n问：{}\n答：".format(len(history), query)

                # 拼接源前缀后，分别对输入提示词（a_ids）与目标答案（b_ids）分词
                prompt = self.prefix + prompt
                a_ids = self.tokenizer.encode(text=prompt, add_special_tokens=False)
                b_ids = self.tokenizer.encode(text=answer, add_special_tokens=False)

                # 按最大长度截断，为特殊 token 预留位置
                if len(a_ids) > self.data_args.max_source_length - 1:
                    a_ids = a_ids[: self.data_args.max_source_length - 1]

                if len(b_ids) > self.data_args.max_target_length - 2:
                    b_ids = b_ids[: self.data_args.max_target_length - 2]

                # 使用 tokenizer 内置方法插入特殊标记并拼接输入与输出序列
                input_ids = self.tokenizer.build_inputs_with_special_tokens(a_ids, b_ids)

                # 记录上下文（提示词）长度，用于将提示词部分的 label 置为 -100（不计算交叉熵损失）
                # if self.model_args.model_name_or_path != "resources/chatglmv2":
                    # context_length = input_ids.index(self.tokenizer.bos_token_id)
                if 'chatglm3' in self.model_args.model_name_or_path:
                    context_length = len(a_ids)
                else:
                    context_length = len(a_ids)  # For ChatGLMv2
                mask_position = context_length - 1
                labels = [-100] * context_length + input_ids[mask_position + 1:]

                pad_len = max_seq_length - len(input_ids)
                # 此处不做定长补齐，留给 LongestSequenceCollator 在组 batch 时按 batch 内最长序列动态补齐
                # input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
                # labels = labels + [self.tokenizer.pad_token_id] * pad_len

                # 将标签中的 pad_token_id 替换为 -100，避免参与损失计算
                if self.data_args.ignore_pad_token_for_loss:
                    labels = [(l if l != self.tokenizer.pad_token_id else -100) for l in labels]

                model_inputs["input_ids"].append(input_ids)
                model_inputs["labels"].append(labels)

                if self.task:
                    task_id = task_dict[examples['task_dataset'][i]]
                    model_inputs["task_id"].append(task_id)

        return model_inputs


class chatglm1_eval(object):
    """ChatGLM 验证/测试阶段数据处理器：仅编码提示词作为生成输入，参考答案单独编码存入 labels。"""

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

    def __call__(self, examples):
        max_target_length = self.data_args.max_target_length
        inputs, targets = [], []

        if self.task:
            task_id = []
            task_dict = json.load(open("data/task_dataset.json", "r"))
            task_dict = task_dict["str2id"]

        for i in range(len(examples[self.prompt_column])):
            # 测试集无标准答案时使用占位文本，确保 targets 与 inputs 长度对齐
            if not examples[self.response_column][i]:
                targets.append("filled in !")
            else:
                targets.append(examples[self.response_column][i])

            if examples[self.prompt_column][i]:
                query = examples[self.prompt_column][i]
                if self.history_column is None or len(examples[self.history_column][i]) == 0:
                    prompt = query
                else:
                    prompt = ""
                    history = examples[self.history_column][i]
                    for turn_idx, (old_query, response) in enumerate(history):
                        prompt += "[Round {}]\n问：{}\n答：{}\n".format(turn_idx, old_query, response)
                    prompt += "[Round {}]\n问：{}\n答：".format(len(history), query)
                inputs.append(prompt)

            if self.task:
                task_id.append(task_dict[examples['task_dataset'][i]])

        # 批量对提示词分词并按 batch 内最大长度 padding
        inputs = [self.prefix + inp for inp in inputs]
        model_inputs = self.tokenizer(inputs,
                                    max_length=self.data_args.max_source_length,
                                    truncation=True,
                                    padding=True)

        # 参考答案单独分词作为 labels（用于评测指标计算或保存对照）
        labels = self.tokenizer(text_target=targets, max_length=max_target_length, truncation=True)

        if self.data_args.ignore_pad_token_for_loss:
            labels["input_ids"] = [
                [(l if l != self.tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
            ]

        model_inputs["labels"] = labels["input_ids"]

        if self.task:
            model_inputs["task_id"] = task_id

        return model_inputs

        


        

