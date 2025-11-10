# RAG-GRPO 进度与计划

## 已完成（至今）
- 环境与服务：已接入本地 Ollama（`http://127.0.0.1:11434`）。可用模型：`qwen3emb`（嵌入，2560 维）与 `baichuan:latest`/`med32B`（生成）。
- 索引构建：47 份 Markdown 文档 → 4957 段；嵌入维度 2560；FAISS `IndexFlatIP` + 向量 L2 归一化，索引与映射文件已生成于 `./indexes/`。
- 查询管线：`rag_query.py` 已改为“仅使用 Ollama”，去除 HF 回退；增加命中摘要与上下文长度显示；支持 `repeat_penalty` 与温度/采样调参；脚本运行验证通过（示例问题返回合理答案）。
- 显示增强：`rag_build_index.py` 加入进度条与信息提示；`rag_query.py` 显示 Top-N 命中与上下文字符数。
- 数据集：`./datasets/medical_grpo.jsonl` 已生成（2504 样本，覆盖 47 文档），可用于 GRPO 训练。
- 奖励函数模块：新增 `./grpo_rewards/medical_style.py` 与 `./grpo_rewards/eval_cli.py`，支持离线校验与调参。

## 当前状态
- RAG 检索与生成闭环已跑通（Ollama→Embedding→FAISS→Ollama→Generate）。
- Smoke test 通过：临床问题如“晚期非小细胞肺癌一线治疗方案有哪些？”可得到结构化答案与引用提示。
- 可进入下一阶段：基于 `临床指南-md` 启动 GRPO 训练。

## 下一步（短期）
- 数据集构建（来源：`./临床指南-md`）
  - 目标：生成/扩充 `./datasets/medical_grpo.jsonl`，每行包含 `messages`、`reference`、可选 `citations/context`。
  - 建议覆盖领域：肺癌、胃肠道肿瘤、血液肿瘤、感染等高频主题；先做 200–500 条训练样本 + 20–50 条评估样本。
- 奖励函数（GRPO）
  - 组成：答案准确性（与 reference 比对）、引用覆盖（含 `[CIT:chunk_id]`）、格式合规（要点式、中文输出）、长度控制（防止冗长）、安全性（避免危险/非指南建议）。
  - 位置：`./grpo_rewards/medical_style.py`（项目定制版）；提供 `reward_med_total` 加权总分与子项函数。
  - 校验：`python d:\unsloth\grpo_rewards\eval_cli.py --dataset d:\unsloth\datasets\medical_grpo.jsonl --num 50 --use_reference_as_completion`。
- 基础模型与训练策略
  - 基础模型：`baichuan-m2-32B`（保持现有选择）。
  - 策略：QLoRA + GRPO（批量规模、rollouts、混合奖励权重需要小规模试跑确定）。
- 参数与管线调试
  - 检索：`--top_k` 与 `--top_n` 调参，建议 `top_n` 4–8；必要时加入主题过滤或轻量重排。
  - 生成：`--max_new_tokens 256–512`、`temperature 0.1–0.3`、`repeat_penalty 1.1–1.25`。

## 目录与文件约定
- 索引：`./indexes/faiss.index`、`./indexes/id_map.json`、`./indexes/chunks.jsonl`（已就绪）。
- 数据集：`./datasets/medical_grpo.jsonl`（已生成）。
- 奖励函数：`./grpo_rewards/medical_style.py`（含 `reward_med_total` 与各子项）。
- 校验CLI：`./grpo_rewards/eval_cli.py`（离线评估与示例）。

## 奖励函数用法（示例）
- 训练脚本中：
  - `from grpo_rewards import reward_med_total`  
  - 传入 TRL 的 `GRPOTrainer(reward_funcs=[reward_med_total, ...])`，额外字段可通过数据集或 `**kwargs` 提供：`reference`、`citations`。
- 离线校验：
  - `python d:\unsloth\grpo_rewards\eval_cli.py --dataset d:\unsloth\datasets\medical_grpo.jsonl --num 50 --use_reference_as_completion`。
- 可调参数：
  - `reward_med_length(min_chars=100, max_chars=800)`；
  - 权重在 `reward_med_total` 中可调整（`w_f, w_c, w_fmt, w_len, w_safe`）。

## 建议命令（参考）
- 查询：
  - `python d:\unsloth\rag_query.py --query "晚期非小细胞肺癌一线治疗方案有哪些？" --index_path d:\unsloth\indexes\faiss.index --id_map_path d:\unsloth\indexes\id_map.json --chunks_path d:\unsloth\indexes\chunks.jsonl --emb_service_url http://127.0.0.1:11434 --emb_service_model qwen3emb --gen_service_url http://127.0.0.1:11434 --gen_service_model baichuan:latest --top_k 20 --top_n 6 --max_new_tokens 512 --temperature 0.2 --top_p 0.95 --repeat_penalty 1.1`
- 索引重建（如需）：
  - `python d:\unsloth\rag_build_index.py --md_root d:\unsloth\临床指南-md --out_dir d:\unsloth\indexes --chunk_size_chars 2000 --overlap_chars 200 --emb_service_url http://127.0.0.1:11434 --emb_service_model qwen3emb`
- 奖励校验：
  - `python d:\unsloth\grpo_rewards\eval_cli.py --dataset d:\unsloth\datasets\medical_grpo.jsonl --num 50 --use_reference_as_completion`

## 任务清单（近期）
- 从 `临床指南-md` 抽取问答对并生成 `datasets/medical_grpo.jsonl`（优先覆盖肺癌、胃癌、感染类主题）。
- 准备评估集与人工核验流程（检索命中与最终答案对齐参考）。
- 确定 GRPO 训练超参数（批量、rollouts、奖励混合权重、学习率等）。
- 运行首轮 GRPO 训练并观察趋势；必要时迭代数据与奖励设计。
- 训练后评估与回收失败样本，补充难例增强鲁棒性。

## 备注与优化方向（可选）
- 首条命中偶有跨主题文档（如胃癌命中入榜），建议加入主题过滤（依据 `doc_id` 或章节标题关键词）或轻量重排（reranker）。
- 如需保留聊天角色分隔，可切换到 Ollama `/api/chat` 并直接传 `messages`，当前为简化模板并走 `/api/generate`。