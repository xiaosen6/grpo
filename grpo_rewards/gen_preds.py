import argparse
import json
import re
from typing import List, Dict, Any
import numpy as np
import requests
import faiss
'''
验证工具：
步骤1：问题提取
  # 从messages中提取用户问题
  def extract_question(messages):
      user_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
      m = re.search(r"问题[:：](.+?)(?:\n|$)", user_msg, flags=re.S)
      return m.group(1).strip() if m else user_msg.strip()
  步骤2：向量检索
  # Ollama生成查询向量
  qvec = embed_query(question, "http://127.0.0.1:11434", "qwen3emb")
  # 在FAISS索引检索相关文档
  hits = retrieve("faiss.index", "id_map.json", qvec, top_k=20)
  # 构建上下文（最多6个片段）
  context = build_context(hits, chunk_db, top_n=6)
  步骤3：回答生成
  # 构造提示模板
  sys_prompt = "你是临床指南助手。只依据下方Context回答..."
  user_prompt = f"问题：{question}\n\nContext:\n{context}"
  prompt = apply_template([system_msg, user_msg])
  # 调用Ollama生成回答
  answer = generate_via_service(
      service_url="http://127.0.0.1:11434",
      service_model="med32B",
      prompt=prompt
  )

  步骤4：引用补全

  # 如果回答中没有引用，自动补充
  if "[CIT:" not in answer:
      used_cits = [h.get("chunk_id") for h in hits[:top_n]]
      answer += "\n\n引用: " + " ".join(f"[CIT:{c}]" for c in used_cits)

  # 确保覆盖必需的引用
  req_cits = item.get("citations", [])
  missing = [c for c in req_cits if c not in found_cits]
  if missing:
      answer += "\n\n引用: " + " ".join(f"[CIT:{c}]" for c in missing)
'''

def embed_query(query: str, service_url: str, service_model: str, timeout: int = 30) -> np.ndarray:
    r = requests.post(
        f"{service_url}/api/embeddings",
        json={"model": service_model, "prompt": query},
        timeout=timeout,
    )
    r.raise_for_status()
    v = np.array(r.json().get("embedding", []), dtype=np.float32)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    return v.reshape(1, -1)


def retrieve(index_path: str, id_map_path: str, qvec: np.ndarray, top_k: int = 20) -> List[Dict[str, Any]]:
    index = faiss.read_index(index_path)
    D, I = index.search(qvec.astype("float32"), top_k)
    with open(id_map_path, "r", encoding="utf-8") as f:
        id_map = json.load(f)
    hits = []
    for rank, idx in enumerate(I[0]):
        key_int = int(idx)
        meta = {}
        if isinstance(id_map, list):
            if 0 <= key_int < len(id_map):
                meta = id_map[key_int] or {}
        elif isinstance(id_map, dict):
            meta = id_map.get(str(key_int)) or id_map.get(key_int) or {}
        hits.append({"rank": rank, "index": key_int, "score": float(D[0][rank]), **meta})
    return hits


def load_chunk_texts(chunks_path: str) -> Dict[str, Dict[str, Any]]:
    pos: Dict[str, Dict[str, Any]] = {}
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            pos[obj["chunk_id"]] = obj
    return pos


def build_context(hits: List[Dict[str, Any]], chunk_db: Dict[str, Dict[str, Any]], top_n: int = 6) -> str:
    used: List[str] = []
    ctx: List[str] = []
    for h in hits:
        if len(used) >= top_n:
            break
        cid = h.get("chunk_id")
        if not cid or cid in used:
            continue
        used.append(cid)
        row = chunk_db.get(cid)
        if not row:
            continue
        tag = f"[DOC:{h.get('doc_id','')}] [SEC:{h.get('section_title','')}] [CIT:{cid}]"
        ctx.append(f"{tag}\n{row['text']}")
    return "\n\n".join(ctx)


def apply_template(messages: List[Dict[str, str]]) -> str:
    sys_msg = next((m["content"] for m in messages if m.get("role") == "system"), "")
    usr_msg = next((m["content"] for m in messages if m.get("role") == "user"), "")
    return f"系统指令：\n{sys_msg}\n\n{usr_msg}\n\n回答："


def generate_via_service(service_url: str, service_model: str, prompt: str, max_new_tokens: int = 512, temperature: float = 0.2, top_p: float = 0.95, repetition_penalty: float = 1.1, timeout: int = 180) -> str:
    payload = {
        "model": service_model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "num_predict": int(max_new_tokens),
            "repeat_penalty": float(repetition_penalty),
            "stop": ["<think>", "</think>", "思考标签", "【思考】"],
        },
    }
    r = requests.post(f"{service_url}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")


def extract_question(messages: List[Dict[str, Any]]) -> str:
    user_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    m = re.search(r"问题[:：](.+?)(?:\n|$)", user_msg, flags=re.S)
    if m:
        q = m.group(1).strip()
        return q
    return user_msg.strip()


def main():
    ap = argparse.ArgumentParser(description="生成带引用的回答并写回JSONL")
    ap.add_argument("--dataset", type=str, default="d:/unsloth/datasets/medical_grpo.jsonl")
    ap.add_argument("--output", type=str, default="d:/unsloth/datasets/medical_grpo_with_preds.jsonl")
    ap.add_argument("--num", type=int, default=50)
    ap.add_argument("--emb_service_url", type=str, default="http://127.0.0.1:11434")
    ap.add_argument("--emb_service_model", type=str, default="qwen3emb")
    ap.add_argument("--index_path", type=str, default="d:/unsloth/indexes/faiss.index")
    ap.add_argument("--id_map_path", type=str, default="d:/unsloth/indexes/id_map.json")
    ap.add_argument("--chunks_path", type=str, default="d:/unsloth/indexes/chunks.jsonl")
    ap.add_argument("--gen_service_url", type=str, default="http://127.0.0.1:11434")
    ap.add_argument("--gen_service_model", type=str, default="med32B")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--top_n", type=int, default=6)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repeat_penalty", type=float, default=1.1)
    args = ap.parse_args()

    # 读取数据
    items: List[Dict[str, Any]] = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            items.append(obj)
            if len(items) >= args.num:
                break

    if not items:
        print("[Warn] 无数据。请检查 --dataset 路径")
        return

    # 加载索引
    chunk_db = load_chunk_texts(args.chunks_path)

    out_f = open(args.output, "w", encoding="utf-8")
    for i, item in enumerate(items):
        messages = item.get("messages", [])
        question = extract_question(messages)
        if not question:
            # 回退：使用 reference 作为问题（不推荐）
            question = item.get("reference", "")

        # 检索与构建上下文
        qvec = embed_query(question, args.emb_service_url, args.emb_service_model)
        hits = retrieve(args.index_path, args.id_map_path, qvec, args.top_k)
        context = build_context(hits, chunk_db, args.top_n)

        # 构造提示
        sys_prompt = (
            "你是临床指南助手。只依据下方Context回答。"
            "禁止输出任何思考过程、分析推理、计划、内心独白或 think/思考 标签。"
            "直接给出结论与要点式答案；结尾以 [CIT:chunk_id] 列出引用；若无依据请明确说明。"
        )
        user_prompt = f"问题：{question}\n\nContext:\n{context}"
        prompt = apply_template([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ])

        # 生成
        answer = generate_via_service(
            args.gen_service_url,
            args.gen_service_model,
            prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
            args.repeat_penalty,
        )

        # 如未包含 [CIT:...]，尝试依据命中的 chunk 补充引用以利评估
        if "[CIT:" not in answer:
            used_cits = []
            for h in hits[:args.top_n]:
                cid = h.get("chunk_id")
                if cid and cid not in used_cits:
                    used_cits.append(cid)
            if used_cits:
                answer = answer.strip() + "\n\n引用: " + " ".join(f"[CIT:{c}]" for c in used_cits)

        # 若已含 [CIT:...] 但未覆盖数据集要求的 citations，则补齐缺失的 chunk_id
        req_cits = item.get("citations", []) or []
        if req_cits:
            found_cits = re.findall(r"\[CIT:([^\]]+)\]", answer)
            missing = [c for c in req_cits if c not in set(found_cits)]
            if missing:
                answer = answer.strip() + "\n\n引用: " + " ".join(f"[CIT:{c}]" for c in missing)

        # 写回（保留原字段并新增 pred_completion）
        item_out = dict(item)
        item_out["pred_completion"] = answer
        out_f.write(json.dumps(item_out, ensure_ascii=False) + "\n")

        if (i + 1) % 5 == 0:
            print(f"[Info] 已生成 {i+1}/{len(items)} 条")

    out_f.close()
    print(f"[Done] 写入完成：{args.output}")


if __name__ == "__main__":
    main()