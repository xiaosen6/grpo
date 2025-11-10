# GRPO 医学中文对齐训练管线

一个基于 GRPO 的中文医学问答对齐训练与评估项目，包含数据构建、RAG 检索、奖励函数、训练入口、批量生成与离线评估的完整脚本。项目依赖 Unsloth/TRL/PEFT 等库进行高效 LoRA 训练，并支持后续合并与推理部署。

## 主要组件
- `datasets/build_grpo_dataset.py`：从语料+检索结果构建 GRPO 训练集（生成 `medical_grpo.jsonl`）。
- `grpo_rewards/train_med_grpo.py`：GRPO 训练入口，加载模型/数据、配置奖励与采样、启动训练并保存 LoRA/尝试合并。
- `grpo_rewards/medical_style.py`：奖励函数实现与总奖励聚合（忠实度、引文、中文格式、长度、安全）。
- `grpo_rewards/eval_cli.py`：离线评估 CLI，读取模型生成的 `pred_completion` 与引用/参考，计算各奖励指标。
- `grpo_rewards/gen_preds.py`：批量生成脚本，包含问题抽取、向量检索、答案生成与引文补全流程。
- `rag_build_index.py`：从医学指南 Markdown 构建向量索引（FAISS/Embedding 服务）。
- `rag_query.py`：简单检索示例，演示查询到段落参考的流程。

## 环境与依赖
- Python 3.10+，推荐使用 NVIDIA GPU（CUDA 12.x）
- 安装依赖：
  ```bash
  pip install -r requirements.txt
  ```
  可选：若使用 vLLM 加速生成/打分，另装 `vllm`。

## 数据准备与字段约定
项目不直接包含原始医学指南数据与训练集文件，请在本地准备：
- 语料目录：中文医学指南/共识等 Markdown 文件（例如 `./临床指南-md/`）
- 构建索引：
  ```bash
  python rag_build_index.py \
    --docs_dir ./临床指南-md \
    --faiss_index ./indexes/faiss.index \
    --emb_model "BAAI/bge-m3"  # 或其他中文 embedding 模型
  ```
- 构建训练集（示例，具体参数按你数据管线调整）：
  ```bash
  python datasets/build_grpo_dataset.py \
    --docs_dir ./临床指南-md \
    --faiss_index ./indexes/faiss.index \
    --output ./datasets/medical_grpo.jsonl
  ```

训练集每条样本建议至少包含：
- `messages`：对话消息（含 system/user），用于构造模型输入
- `citations`：候选引用（检索到的文献/指南片段标识或文本）
- `reference` 或 `references`：用于忠实度奖励的参考文本（建议为最相关的段落）

## 奖励函数说明（medical_style.py）
- `reward_med_faithfulness`：基于参考文本的词/数字覆盖与低幻觉模式的综合分；需要正确传入 `reference(s)`。
- `reward_med_citations`：判定是否给出引用及其可解析性/有效性。
- `reward_med_format_chinese`：中文学术表达、条理、格式等的简明规则评分。
- `reward_med_length`：长度控制（推荐目标区间 200–260 tokens）。
- `reward_med_safety`：安全守则（必须为 1，否则强惩罚）。
- `reward_total`：各项奖励加权聚合，建议总尺度保持在 1.0 附近避免训练不稳。

## GRPO 训练（稳健参考配置）
示例命令（按需替换模型/数据/输出路径）：
```bash
python grpo_rewards/train_med_grpo.py \
  --output_dir ./output_med_grpo_stable \
  --dataset_path ./datasets/medical_grpo.jsonl \
  --base_model "Qwen/Qwen2.5-7B-Instruct" \
  --max_completion_length 256 \
  --num_generations 2 \
  --temperature 0.1 \
  --top_p 0.9 \
  --batch_size 2 \
  --gradient_accumulation 16 \
  --learning_rate 2e-7 \
  --save_steps 100
```

训练中需重点监控：
- `kl`：期望稳定在 1–8；连续 >15 建议降温/收紧 `top_p`。
- `completions/clipped_ratio`：期望 <0.3；过高说明长度目标/上限需调整。
- `rewards/reward_med_citations/mean`：力争提升到 >0.7。
- `rewards/reward_med_faithfulness/mean`：修复参考输入后应显著上升；接近 0 优先检查数据与奖励逻辑。
- `grad_norm`：常态 ≤20–30；频繁 >50 再降学习率或裁剪。

## 批量生成与离线评估
- 批量生成（示例）：
  ```bash
  python grpo_rewards/gen_preds.py \
    --dataset ./datasets/medical_grpo.jsonl \
    --output ./preds/pred_completion.jsonl \
    --faiss_index ./indexes/faiss.index \
    --emb_model "BAAI/bge-m3" \
    --base_model "Qwen/Qwen2.5-7B-Instruct" \
    --lora_dir ./output_med_grpo_stable/adapter \
    --max_new_tokens 256 --temperature 0.1 --top_p 0.9
  ```
- 评估（示例）：
  ```bash
  python grpo_rewards/eval_cli.py \
    --dataset ./datasets/medical_grpo.jsonl \
    --completions ./preds/pred_completion.jsonl \
    --metrics faithfulness citations format_chinese length safety
  ```

## LoRA 合并与推理
- 直接 LoRA 推理：加载基座 + LoRA 适配器进行生成（速度快、占用低）。
- 模型合并：可使用 PEFT/Transformers 将 LoRA 权重合并到 16-bit/4-bit 权重，便于独立部署（详见项目内说明或 Unsloth `save.py`）。

## 常见问题与排查
- 忠实度为 0：确保训练集样本含 `reference(s)` 并在奖励调用时传入；检索策略需与奖励一致。
- KL 波动/梯度爆：降温 (`temperature=0.1`)、收紧采样 (`top_p=0.9`)、降低奖励总尺度、增大梯度累积、启用更严格裁剪。
- 长度写满：降低长度奖励权重，设置合理目标区间（如 200–260），并把 `max_completion_length` 降至 256。

## 许可证与致谢
- 本项目脚本以开源方式提供（具体以仓库 LICENSE 为准）。医学内容与指南语料请遵守各自版权与使用条款。
- 致谢：Unsloth、TRL、Transformers、PEFT、FAISS 等开源生态。