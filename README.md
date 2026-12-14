# ER-MedRAG 医学证据问答

这是一个运行在 Apple Silicon Mac 上的 ER-MedRAG 课程复现项目。输入英文医学题目后，系统从本地文献库检索证据，用抽取器将原文压缩成「条件 → 关系 → 结论」三元组，再由答题器根据题干、选项和三元组给出答案。网页同时展示答案、证据片段和 PubMed 编号（PMID），便于回到原文核对。

## 1. 项目背景

医学问答既需要找到相关知识，也需要判断一段证据是否支持题目中的结论。检索增强生成（RAG）把文献提供给模型，但检索结果可能包含相似疾病、不同研究人群和无关细节。ER-MedRAG 将工作拆成抽取和答题两个阶段。抽取器从检索片段中提炼事实之间的关系，答题器结合这些关系判断哪个选项最合适。[原论文](https://doi.org/10.1007/s44443-026-00825-0)

本项目把这条流程缩小到单机课程演示。使用同一个 Qwen3.5-2B 4-bit 基座，为抽取和答题分别训练 LoRA 适配器。4-bit 量化降低基座权重的存储开销，LoRA 将训练集中在少量新增参数上。仓库包含两份训练好的适配器，问答过程在本地完成。[量化基座](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit)

## 2. 快速演示

使用 Apple Silicon Mac，先安装 [uv](https://docs.astral.sh/uv/)。在终端运行以下命令。

```bash
git clone https://github.com/IcarusLee/ER-MedRAG.git
cd ER-MedRAG
bash start.sh
```

1. 终端显示地址后，进入本地网页。[打开演示](http://127.0.0.1:8000)
2. 点击 **MedQA**、**MedMCQA** 或 **PubMedQA** 载入一道题，再点击「检索并作答」。也可以粘贴自己的英文题目。选择题用 `A. ...` 到 `D. ...`，每个选项另起一行。只输入题干时，系统在 `Yes`、`No`、`Maybe` 中作答。
3. 左侧显示抽取结果。点击「查看证据原文」可展开文献片段，通过 PMID 可打开 PubMed 条目。右侧显示选中的答案。
4. 服务在终端前台运行，按 `Ctrl+C` 停止。

首次启动时，脚本会用 `uv` 配置 Python 3.12 和锁定的依赖，下载约 90 MB 的公开语料并建立索引，再缓存约 1.7 GB 的量化基座。请确保能访问 GitHub 原始文件和 Hugging Face。下载中断后重新运行 `bash start.sh` 即可。已有完整缓存和索引的目录可离线启动。无需 API 密钥，也无需重新训练。

项目用于课程演示，三道题的验收结果不能代表临床准确率。

## 3. 从题目到答案

```text
英文题干与选项 → BM25 召回摘要 → 句子窗口打分 → 抽取证据三元组
                                                     ↓
网页展示原文与最终答案 ← 选出答案 ← 题干、选项与证据三元组
```

### 文献检索

用 SQLite FTS5 给三个 PubMed 分片和 PubMedQA 的 `CONTEXTS` 建索引，按 PMID 去重后得到 **42,408** 篇摘要记录。查询时从题干和选项中提取英文关键词，用 BM25 取前 12 篇候选文献。标题词项在 BM25 中权重更高。

对每篇候选文献生成单句和相邻双句窗口。窗口得分取决于匹配词的稀有度、是否出现在选项中，以及窗口的词项数量。稀有词和选项词获得更高权重，每篇文献保留得分最高的连续片段。这样可以把抽取器的输入缩小到摘要中与题目最相关的几句。[检索实现](er_medrag/data.py)

### 三元组抽取

抽取器逐段读取「题干与选项 + 检索片段」，返回一条由 `condition`、`relation` 和 `conclusion` 组成的 JSON 记录。片段缺乏有用事实时，模型可返回空对象。程序校验字段格式，并检查条件和结论中的有效词项是否出现在标题或证据片段中，通过检查的三元组附上原文和 PMID。关系的医学语义仍可通过网页中的原文核对。[抽取实现](er_medrag/extractor.py)

以 PubMedQA 的演示题为例，题目询问舌下静脉曲张与高血压是否存在关联。实际抽取结果如下。[证据来源 PMID 26163474](https://pubmed.ncbi.nlm.nih.gov/26163474/)

```json
{
  "condition": "Sublingual varices",
  "relation": "were associated with",
  "conclusion": "Hypertension"
}
```

### 本地答题

答题器读取题干、候选选项和抽取出的三元组，并比较候选答案字母对应的模型分数。为减小选项位置对结果的影响，程序循环轮换选项顺序，让每个选项在每个位置评分一次。各轮分数映回原选项后相加，分数最高的选项作为最终答案。上面的 PubMedQA 示例最终选择 `Yes`。[答题实现](er_medrag/respondent.py)

前端先通过 `POST /api/extract` 请求检索和抽取，拿到结果后就显示证据。随后通过 `POST /api/answer` 传入题目和三元组。抽取结果为空时，页面显示证据不足。两条接口均由本机 Python HTTP 服务提供。[服务端实现](er_medrag/server.py) · [页面逻辑](er_medrag/static/app.js)

## 4. 数据与训练过程

| 数据 | 在项目中的用途 |
| --- | --- |
| PubMed 文献分片 | 为检索模块提供标题、摘要和 PMID |
| MedMCQA | 训练集提供题目、解析和单选答案。演示题来自开发集 |
| PubMedQA | 摘要上下文用于检索。非测试条目提供抽取标注和判断题标签。演示题来自测试集 |
| MedQA-USMLE | 四选项测试文件提供一道临床推理演示题 |

人工标注保存在 `training/`。MedMCQA 标注用原始文件行号关联题目与解析，PubMedQA 标注用 PMID 和段落索引定位原文。仓库中的 MedMCQA 训练文件保留原始前 109 行，覆盖全部项目标注。训练数据和验证数据以原始记录划分，再在各自分区内构造样本。三道演示题留作端到端验收，PubMedQA 测试题的文献上下文作为可检索证据。[MedMCQA 标注](training/medmcqa.tsv) · [PubMedQA 标注](training/pubmedqa.tsv)

[三道演示题](data/examples.json)只保留题面和展示配置，标准答案由验收模块单独核对。题目和训练样本来自 [MedQA](https://github.com/jind11/MedQA)、[MedMCQA](https://github.com/medmcqa/medmcqa) 和 [PubMedQA](https://github.com/pubmedqa/pubmedqa)。[语料准备程序](er_medrag/corpus.py)从固定版本的 [MedRAG PubMed](https://huggingface.co/datasets/MedRAG/pubmed) 和 PubMedQA 下载数据并验证 SHA-256。[测试集 PMID 清单](training/pubmedqa_test_ids.txt)用于排除留出题。

### 抽取器训练

将人工标注的三元组作为监督目标。对不相关的题目与片段组合，使用空对象作为监督目标。训练集有 **48 条**提示，包含 42 条有标注证据和 6 条负样本。验证集有 **8 条**提示，包含 7 条有标注证据和 1 条负样本。用 MLX 对最后 8 层加 LoRA 做 **120 步**监督微调，模型学习从片段输出三元组或跳过不相关证据。[样本构建与训练](er_medrag/training.py) · [抽取训练日志](artifacts/adapter/train.log)

### 答题器训练

从两个数据集中挑出 **35 道训练题**。每道题构造两条提示，一条含标注三元组，另一条额外加入两条干扰三元组并打乱选项。其余 7 道题各构造一条验证提示。使用 70 条训练提示，对最后 4 层加 LoRA 做 **40 步**监督微调，学习把题目和三元组映射到答案字母。[答题样本构建](er_medrag/respondent_training.py) · [监督微调日志](artifacts/respondent/train.log)

以监督微调后的模型为参考，再做选项级 GRPO（组相对策略优化）。每组对应一道题，从合法选项中采样 6 次。选对奖励为 1，选错奖励为 0。对同组奖励做标准化，得到每次作答的相对优势。含有正确和错误样本的组用于更新，每组做两次优化。训练对策略目标中的概率比做截断，并用 KL 散度约束当前分布与参考分布之间的偏离。在 Apple M4（16 GB）上的交付训练共采样 16 组，执行 20 次 GRPO 更新，答题器两阶段训练总耗时约 1 分 55 秒。[GRPO 实现](er_medrag/respondent_training.py) · [GRPO 训练日志](artifacts/respondent/grpo.log)

### 与原论文的实现对应

| 环节 | 原论文方法 | 本项目实现 |
| --- | --- | --- |
| 检索 | BM25 粗召回，MedCPT 用稠密表示重排 | BM25 粗召回，按词项打分选择摘要句子窗口 |
| 抽取器 | 对三元组偏好对做 DPO（直接偏好优化） | 在人工标注及负样本上做 4-bit LoRA 监督微调 |
| 答题器 | 按组采样模型回复，并基于正确性和格式奖励做 GRPO | 监督微调后，用正确性奖励对合法选项做小规模 GRPO |

课程复现的验证范围是本地检索、抽取和答题的端到端运行。下面的三题结果用于确认课程演示流程。[原论文方法与评估](https://doi.org/10.1007/s44443-026-00825-0)

## 5. 验收结果和复现命令

| 数据集 | 演示题与原始切分 | 实测答案 | 实测抽取证据 |
| --- | --- | --- | --- |
| MedQA | 非典型苯丙酮尿症，四选项测试集第 258 条 | D · Tetrahydrobiopterin（四氢生物蝶呤） | [PMID 27135](https://pubmed.ncbi.nlm.nih.gov/27135/) |
| MedMCQA | 肝素的拮抗剂，开发集 `c628fd13-7ada-40eb-917a-1de334a5ee5b` | B · Protamine sulphate（硫酸鱼精蛋白） | [PMID 16545](https://pubmed.ncbi.nlm.nih.gov/16545/) |
| PubMedQA | 舌下静脉曲张与高血压是否相关，测试集 `26163474` | Yes | [PMID 26163474](https://pubmed.ncbi.nlm.nih.gov/26163474/) |

浏览器和命令行均在离线模式下跑通三道题，模型输出与标准答案一致。MedMCQA 演示题按召回排序取前 5 条通过校验的三元组，用于网页展示和答题。验收同时核对预期来源是否被召回、抽取结果能否追溯到检索片段，以及空输入、证据不足时的处理。

首次启动成功后，在项目根目录按需运行下列命令。重训会覆盖仓库中的适配器和日志。

```bash
export HF_HUB_OFFLINE=1
./.venv/bin/python -m er_medrag prepare           # 重建索引并生成抽取训练样本
./.venv/bin/python -m er_medrag train             # 重训抽取适配器
./.venv/bin/python -m er_medrag train-respondent  # 生成答题样本并重训答题适配器
./.venv/bin/python -m er_medrag check             # 验收三个端到端案例
```

只验收当前权重时可直接运行最后一条。`check --retrieval-only` 单独检查检索，`check --local` 检查检索和三元组抽取。

## 6. 文件导航

| 位置 | 内容 |
| --- | --- |
| [`start.sh`](start.sh) | 在 8000 端口启动本机服务 |
| [`er_medrag/`](er_medrag/) | 检索、抽取、答题、训练、验收和网页实现 |
| [`data/`](data/) | 演示题、MedMCQA 训练子集及首次启动时下载的 PubMedQA 数据 |
| [`training/`](training/) | 人工标注的证据三元组 |
| `RAG/pubmed/chunk/` · `artifacts/index.sqlite3` | 首次启动时下载的文献分片和本地构建的索引 |
| [`artifacts/adapter/`](artifacts/adapter/) · [`artifacts/respondent/`](artifacts/respondent/) | 两份适配器、训练配置和日志 |
| `.cache/huggingface/` | 首次启动时下载的 4-bit 基座缓存 |
| [`uv.lock`](uv.lock) | Python 依赖版本锁定文件 |
