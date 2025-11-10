import argparse
import os
from typing import List, Dict, Any

import torch
from datasets import load_dataset, Dataset

# 
try:
    from unsloth.models.rl import PatchFastRL  
    try:
        PatchFastRL()
    except TypeError:
        PatchFastRL("grpo")   
    except Exception as e:
        print(f"⚠️ Unsloth RL patch not applied; using vanilla TRL. Details: {e}")
except Exception as _e:
    try:
        # Fallback: some versions export functions differently
        from unsloth.models import rl as _unsloth_rl
        if hasattr(_unsloth_rl, "patch_trl_rl_trainers"):
            _unsloth_rl.patch_trl_rl_trainers("grpo")
        else:
            print(f"⚠️ Unsloth RL patch unavailable; using vanilla TRL. Details: {_e}")
    except Exception as _e2:
        print(f"⚠️ Unsloth RL patch not found; using vanilla TRL. Details: {_e2}")

from unsloth import FastLanguageModel

# TRL GRPO 
try:
    from trl import GRPOConfig, GRPOTrainer
except Exception as e:
    raise RuntimeError(
        "TRL with GRPO is required (>=0.8.6). Please ensure trl is installed with GRPO support."
    ) from e


from medical_style import (
    reward_med_total,
    reward_med_citations,
    reward_med_format_chinese,
    reward_med_result_first,
    reward_med_length,
    reward_med_safety,
)


def parse_args():
    ap = argparse.ArgumentParser(description="Offline GRPO training with medical rewards")
    ap.add_argument("--dataset", type=str, required=True,
                    help="Path to JSONL/JSON dataset (must contain messages/reference/citations)")
    ap.add_argument("--base_model_path", type=str, required=True,
                    help="Local path or HF ID for base model (offline recommended)")
    ap.add_argument("--output_dir", type=str, default="d:/unsloth/outputs/med_grpo")
    ap.add_argument("--max_prompt_length", type=int, default=1024)
    ap.add_argument("--max_completion_length", type=int, default=512)
    ap.add_argument("--num_steps", type=int, default=1000)
    ap.add_argument("--save_steps", type=int, default=250)
    ap.add_argument("--batch_size", type=int, default=4,
                    help="per_device_train_batch_size. Should be a multiple of num_generations")
    ap.add_argument("--num_generations", type=int, default=4,
                    help="Number of rollouts per prompt")
    ap.add_argument("--gradient_accumulation_steps", type=int, default=4)
    ap.add_argument("--learning_rate", type=float, default=5e-6)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--use_vllm", action="store_true", default=False,
                    help="Use vLLM for fast generation during GRPO (if supported by TRL version).")
    ap.add_argument("--min_chars", type=int, default=100)
    ap.add_argument("--max_chars", type=int, default=800)
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--load_in_4bit", action="store_true", default=False,
                    help="Load base model in 4-bit for memory saving. LoRA training on 16-bit is recommended for RL.")
    return ap.parse_args()


def load_model_and_tokenizer(base_model_path: str, max_seq_length: int, lora_rank: int, load_in_4bit: bool):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_path,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,  # False -> LoRA 16-bit; True -> QLoRA 4-bit
        fast_inference=False,       
        max_lora_rank=lora_rank,
        gpu_memory_utilization=0.9,
    )

    # + LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=lora_rank,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    return model, tokenizer


def load_train_dataset(dataset_path: str):
    ext = os.path.splitext(dataset_path)[1].lower()
    cache_dir = os.environ.get("HF_DATASETS_CACHE") or os.environ.get("HF_HOME") or "/tmp/hf_datasets"
    if ext in (".jsonl", ".json"):
        try:
            ds = load_dataset("json", data_files=dataset_path, split="train", cache_dir=cache_dir)
            return ds
        except Exception as e:
            print(f"⚠️ load_dataset json builder failed; falling back to memory dataset: {e}")
    else:
        raise ValueError(f"Unsupported dataset extension: {ext}. Use .json or .jsonl")

    import json
    data = []
    if ext == ".jsonl":
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data.append(json.loads(line))
    else:  # .json
        with open(dataset_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            data = obj
        elif isinstance(obj, dict):
            for key in ("data", "train"):
                if key in obj and isinstance(obj[key], list):
                    data = obj[key]
                    break
            if not data and obj:
                first_val = next(iter(obj.values()))
                if isinstance(first_val, list):
                    data = first_val
        if not isinstance(data, list) or not data:
            raise ValueError("JSON must contain a list of samples or a dict with list values.")

    return Dataset.from_list(data)


def build_grpo_config(args):
    """Create GRPOConfig, compatible across TRL versions."""
    try:
        return GRPOConfig(
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type="cosine",
            optim="adamw_torch",  
            logging_steps=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_generations=args.num_generations,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            max_steps=args.num_steps,
            save_steps=args.save_steps,
            max_grad_norm=0.1,
            temperature=args.temperature,
            top_p=args.top_p,
            report_to="none",
            output_dir=args.output_dir,
            use_vllm=args.use_vllm,
        )
    except TypeError:
        
        return GRPOConfig(
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type="cosine",
            optim="adamw_torch",
            logging_steps=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_generations=args.num_generations,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            max_steps=args.num_steps,
            save_steps=args.save_steps,
            max_grad_norm=0.1,
            temperature=args.temperature,
            top_p=args.top_p,
            report_to="none",
            output_dir=args.output_dir,
        )

# 训练器构建
def build_trainer(model, tokenizer, reward_funcs, args, train_ds):

    try:
        return GRPOTrainer(
            model=model,
            tokenizer=tokenizer,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_ds,
        )
    except TypeError:
        
        return GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_ds,
        )


def _template_from_messages(messages: List[Dict[str, Any]]) -> str:
    sys_msg = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    usr_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    return f"系统指令：\n{sys_msg}\n\n{usr_msg}\n\n回答："


# 消息结构转换用于GRPO的prompt
def _template_from_messages(messages: List[Dict[str, Any]]) -> str:
    sys_msg = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    usr_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    return f"系统指令：\n{sys_msg}\n\n{usr_msg}\n\n回答："

# 确保数据集中存在prompt，并透传reference/citations以供奖励函数使用
def ensure_prompt_column(ds: Dataset) -> Dataset:
    def map_fn(x: Dict[str, Any]) -> Dict[str, Any]:
        prompt_val = x.get("prompt")
        if isinstance(prompt_val, str) and prompt_val.strip():
            prompt = prompt_val
        else:
            messages = x.get("messages") or []
            prompt = _template_from_messages(messages)
            if not prompt.strip():
                # 兜底：instruction/question/reference
                base = x.get("instruction") or x.get("question") or x.get("reference") or ""
                prompt = f"问题：{base}\n\n回答："
        out: Dict[str, Any] = {"prompt": prompt}
        if "reference" in x:
            out["reference"] = x.get("reference")
        if "citations" in x:
            out["citations"] = x.get("citations")
        return out
    return ds.map(map_fn, desc="Adding prompt/reference/citations")


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    
    max_seq_length = args.max_prompt_length + args.max_completion_length
    model, tokenizer = load_model_and_tokenizer(
        base_model_path=args.base_model_path,
        max_seq_length=max_seq_length,
        lora_rank=args.lora_rank,
        load_in_4bit=args.load_in_4bit,
    )

    
    train_ds = load_train_dataset(args.dataset)
    # 补充prompt字段传递引用信息
    train_ds = ensure_prompt_column(train_ds)

    
    training_args = build_grpo_config(args)

    
    def reward_total(prompts, completions, **kwargs):
        
        return reward_med_total(
            prompts=prompts,
            completions=completions,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            **kwargs,
        )

    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        reward_funcs=[
            reward_total,
            reward_med_citations,
            reward_med_format_chinese,
            reward_med_result_first,
            reward_med_length,
            reward_med_safety,
        ],
        args=training_args,
        train_ds=train_ds,
    )

    print(f"🚂 Starting GRPO training on {len(train_ds)} examples...")
    trainer.train()

    
    model.save_pretrained(os.path.join(args.output_dir, "grpo_checkpoint"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "grpo_checkpoint"))
    print("💾 GRPO checkpoint saved!")

    
    try:
        model.save_pretrained_merged(
            save_directory=os.path.join(args.output_dir, "final_merged_model"),
            tokenizer=tokenizer,
            save_method="merged_16bit",
        )
        print("✅ Merged model saved to: final_merged_model/")
    except Exception as e:
        print(f"⚠️ Could not save merged model: {e}")
        print("Final model saved as LoRA adapter only")


if __name__ == "__main__":
    main()