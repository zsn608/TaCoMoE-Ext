# TaCoMoE-Ext

本项目为论文 **《Task-aware Contrastive Mixture of Experts for Quadruple Extraction in Conversations with Code-like Replies and Non-opinion Detection》 (EMNLP 2025)** 的完整复现与补全仓库。

在原作者公开代码的基础上，本项目补齐了缺失的**多任务指令数据生成脚本**（`tools/build_data.py`）与**文本到全局 Span 下标对齐评测脚本**（`tools/evaluate.py`），打通了从 DiaASQ 原始数据构造、模型微调推理到官方指标评测的完整端到端流程。

<img src="imgs/asq_model.png" alt="TaCoMoE Architecture" style="width:630px; background-color:white; padding:10px; border-radius:8px;" />

---

## 一、核心补全脚本说明

| 新增文件路径 | 核心功能 | 关键实现细节 |
| :--- | :--- | :--- |
| `tools/build_data.py` | **多任务指令数据生成** | 将 DiaASQ 原始数据逐语句（utterance-level）转换为 8 个多任务指令数据（`reply`、`targets`、`aspects`、`opinions`、`quadruples`、`target-aspect`、`target-opinion`、`aspect-opinion`）；实现论文中的 **GCDS** 代码化回复结构（`Graph[...]{entity_list, triple_list}`）、`<root>` 到当前句的回复链上下文拼接，以及 **NOD**（无观点句输出 `statement-non-opinion` / `不含意见`），同时支持中英文与消融开关。 |
| `tools/evaluate.py` | **下标对齐与官方评测** | 将模型逐语句输出的文本（`test_predictions.json`）精准还原为 DiaASQ 全局 token span 下标，并自动调用 DiaASQ 官方评测脚本（`src/run_eval.py`）计算各项 P/R/F1，同时额外汇报文本级四元组 F1 与 Non-opinion Detection (NOD) 指标。内置**回复链因果优先搜索**、**同句/跨句联合距离消歧**（`joint_quad_spans` / `joint_pair_spans`）、**元素内逗号切分校验**与**中英字母数字词边界保护**。 |

---

## 二、项目目录结构

```text
TaCoMoE-Ext/
├── data/                       # 多任务指令数据（完整目录请从下方 Google Drive 下载）
│   ├── en/                     # 英文多任务指令数据
│   ├── zh/                     # 中文多任务指令数据
│   └── task_dataset.json       # 8 个多任务的 ID 映射表
├── experiments/                # 实验启动脚本（如 run_tacomoe.bash）与 DeepSpeed 配置
├── imgs/                       # 论文模型架构图等可视化资源
├── resourses/                  # 外部依赖资源与配置文件
├── results/                    # 模型预测输出与评测结果目录
├── scripts/                    # 训练与推理 Shell 脚本
├── src/                        # TaCoMoE 核心源码（MMoELoRA、对比损失、数据处理器等）
├── tools/
│   ├── build_data.py           # 【新增】DiaASQ -> TaCoMoE 多任务指令数据生成脚本
│   └── evaluate.py             # 【新增】文本输出 -> 全局 Span 下标对齐与官方评测脚本
├── run_tacomoe.py              # 顶层训练/推理入口
├── run_tacomoe_all.py          # 统一训练与预测入口（支持 Qwen2-7B-Instruct / ChatGLM3-6B）
├── requirements.txt            # Python 依赖清单
└── README.md                   # 项目说明文档
```

---

## 三、环境与模型准备

### 1. 软硬件环境
* **GPU**：NVIDIA GeForce RTX 4090 (24GB)
* **框架**：PyTorch 2.2.0 + CUDA 12.1、DeepSpeed 0.13.1 (ZeRO-2, BF16)、Transformers 4.42.0、PEFT 0.4.0

安装依赖：
```bash
pip install -r requirements.txt
```

### 2. 数据集获取（Google Drive）
由于 `data/` 目录中部分构造好的训练数据文件体积超过 GitHub 单文件上传限制，已将完整 `data` 文件夹托管至 Google Drive（包含 `en/`、`zh/` 及 `task_dataset.json`）。你可以选择**直接下载现成数据**，或参考步骤 1 自行运行 `tools/build_data.py` 重新生成。

* **Google Drive 完整 `data` 文件夹下载链接：** [点击下载完整 data 文件夹](https://drive.google.com/drive/folders/1j0mFdriLZKg_5No_EJJYjMezPsL5LnGs?usp=sharing)

#### 下载与放置方式
* **方式一：浏览器下载**
  打开上方链接下载完整 `data` 文件夹，解压后直接放到项目根目录，覆盖/补全原有 `data/` 目录即可。
* **方式二：Linux 服务器命令行直接拉取（推荐）**
  ```bash
  pip install gdown
  gdown --folder "[https://drive.google.com/drive/folders/1j0mFdriLZKg_5No_EJJYjMezPsL5LnGs?usp=sharing](https://drive.google.com/drive/folders/1j0mFdriLZKg_5No_EJJYjMezPsL5LnGs?usp=sharing)" -O ./data
  ```

放置完成后的目录结构应如下所示：
```text
TaCoMoE-Ext/
└── data/
    ├── en/
    │   └── task/
    │       ├── train.json      # 英文多任务训练集
    │       ├── valid.json      # 英文多任务验证集
    │       ├── test.json       # 英文测试集（仅四元组任务）
    │       └── test_all.json   # 英文测试集（含全部 8 个任务，可用于 Oracle 自检）
    ├── zh/
    │   └── task/               # 中文多任务数据（同上）
    └── task_dataset.json       # 8 任务 ID 映射表
```

### 3. 原始数据集与底座模型
* **原始数据集**：如需从头重新生成数据或运行官方评测，请从 [DiaASQ 官方仓库](https://github.com/unikcc/DiaASQ) 下载数据集，并放在与本项目同级的 `../DiaASQ` 目录（或通过 `--src` / `--diaasq_root` 指定路径）。
* **底座模型**：支持 [Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct) 与 [ChatGLM3-6B](https://huggingface.co/THUDM/chatglm3-6b)。

---

## 四、完整复现与运行步骤

### 步骤 1：生成多任务指令数据（`tools/build_data.py`，如已下载 Google Drive 数据可跳过）

将 DiaASQ 原始数据转换为 TaCoMoE 格式的 `.jsonl` 数据（将在输出目录生成 `train.json`、`valid.json`、`test.json` 及包含全部 8 个任务的 `test_all.json`）：

```bash
# 生成英文多任务指令数据
python tools/build_data.py \
    --src ../DiaASQ/data/dataset \
    --lang en \
    --out data/en/task

# 生成中文多任务指令数据
python tools/build_data.py \
    --src ../DiaASQ/data/dataset \
    --lang zh \
    --out data/zh/task
```

**常用参数与消融开关：**
* `--src`：DiaASQ 数据集根目录（默认 `../DiaASQ/data/dataset`）
* `--lang`：语言选择 `en` 或 `zh`（默认 `en`）
* `--out`：输出目录（默认 `data/{lang}/task`）
* `--no_nod`：消融实验（w/o NOD，训练时忽略无观点语句）
* `--no_structure`：消融实验（w/o Structure，输入中去除 GCDS 回复结构文本）
* `--no_reply_task`：消融实验（w/o T_Reply，去掉回复结构分析辅助任务）

---

### 步骤 2：模型训练与预测

可通过项目脚本或顶层入口启动训练与推理（以官方脚本为例）：

```bash
bash experiments/run_tacomoe.bash
```

推理完成后，将在预测输出目录生成 `test_predictions.json`（jsonl 格式，`target` 字段为模型生成的文本输出）。

---

### 步骤 3：下标对齐与官方评测（`tools/evaluate.py`）

#### 1) 对模型预测结果进行下标对齐并评测
```bash
python tools/evaluate.py \
    --pred results/pred/en/test_predictions.json \
    --gold ../DiaASQ/data/dataset/jsons_en/test.json \
    --lang en \
    --diaasq_root ../DiaASQ
```

#### 2) Oracle 上限自检（验证下标还原精度）
直接将 `build_data.py` 生成的金标文件 `test_all.json` 作为预测输入，用于检验文本到全局 Span 下标还原的理论上限（在英文验证集 / 中文验证集 / 英文测试集上的 Oracle 还原上限分别为 **96.57% / 95.75% / 96.79%**）：

```bash
python tools/evaluate.py \
    --pred data/en/task/test_all.json \
    --gold ../DiaASQ/data/dataset/jsons_en/test.json \
    --lang en
```

**常用参数说明：**
* `--pred`：（必填）模型预测的 jsonl 文件路径（或 `test_all.json`）
* `--gold`：（必填）DiaASQ 原始标注测试/验证集路径
* `--lang`：语言选择 `en` 或 `zh`（默认 `en`）
* `--diaasq_root`：DiaASQ 官方仓库根目录，用于加载 `src/run_eval.py`（默认 `../DiaASQ`）
* `--elements_from`：`auto`（优先使用单元素/二元组子任务预测）或 `quad`（一律从四元组预测推导），默认 `auto`
* `--save_pred`：（可选）保存还原后的 DiaASQ 标准格式预测 JSON 文件路径

---

## 五、复现结果（DiaASQ 英文测试集）

底座模型：`Qwen2-7B-Instruct`，硬件：单卡 RTX 4090 (24GB)，DeepSpeed ZeRO-2 (BF16)：

| 实验版本 | Target F1 | Aspect F1 | Opinion F1 | Triplet F1 | **Quadruple F1 (主指标)** | Non-opinion F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 复现 Epoch 1（2,923 步） | 67.51* | 61.77* | 57.08* | 40.51 | **37.36** | 78.55 |
| 复现 Epoch 2（5,846 步，初版映射） | 87.46 | 74.49 | 59.41 | 43.06 | **40.35** | 84.57 |
| **复现 Epoch 2（联合位置消歧 `evaluate.py`）** | **87.51** | **74.49** | **59.41** | **45.00** | **42.29** | **84.57** |
| 原论文 TaCoMoE-Qwen2（4×4090 3 种子均值） | 91.26 | 77.81 | 64.34 | 47.96 | **45.75** | / |

---

## 六、参考与致谢

* **原论文**：*Task-aware Contrastive Mixture of Experts for Quadruple Extraction in Conversations with Code-like Replies and Non-opinion Detection* (EMNLP 2025)
* **原作者仓库**：[he2720/TaCoMoE](https://github.com/he2720/TaCoMoE)
* **基准数据集**：[unikcc/DiaASQ](https://github.com/unikcc/DiaASQ)
