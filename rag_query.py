import json, argparse
import numpy as np
import requests
import faiss

# 仅使用 Ollama 嵌入

def embed_query(query, service_url, service_model, timeout=30):
    r = requests.post(
        f"{service_url}/api/embeddings",
        json={"model": service_model, "prompt": query},
        timeout=timeout,
    )
    r.raise_for_status()
    v = np.array(r.json()["embedding"], dtype=np.float32)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    return v.reshape(1, -1)

# 检索（兼容 id_map 为 list 或 dict(str/int)）

def retrieve(index_path, id_map_path, qvec, top_k=20):
    index = faiss.read_index(index_path)
    D, I = index.search(qvec.astype('float32'), top_k)
    with open(id_map_path, 'r', encoding='utf-8') as f:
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
        hits.append({'rank': rank, 'index': key_int, 'score': float(D[0][rank]), **meta})
    return hits

# 读取 chunk 文本

def load_chunk_texts(chunks_path):
    pos = {}
    with open(chunks_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            pos[obj['chunk_id']] = obj
    return pos

# 组装上下文（防御 chunk_id 缺失）

def build_context(hits, chunk_db, top_n=6):
    used = []
    ctx = []
    for h in hits:
        if len(used) >= top_n:
            break
        cid = h.get('chunk_id')
        if not cid or cid in used:
            continue
        used.append(cid)
        row = chunk_db.get(cid)
        if not row:
            continue
        tag = f"[DOC:{h.get('doc_id','')}] [SEC:{h.get('section_title','')}] [CIT:{cid}]"
        ctx.append(f"{tag}\n{row['text']}")
    return "\n\n".join(ctx)

# 简单模板（不依赖 HF）

def apply_template(messages):
    sys_msg = next((m['content'] for m in messages if m['role']=='system'), '')
    usr_msg = next((m['content'] for m in messages if m['role']=='user'), '')
    return f"系统指令：\n{sys_msg}\n\n{usr_msg}\n\n回答："

# 仅使用 Ollama 生成

def generate_via_service(service_url, service_model, prompt, max_new_tokens=512, temperature=0.2, top_p=0.95, repetition_penalty=1.1, timeout=180):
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
        }
    }
    r = requests.post(f"{service_url}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")

# 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query', required=True)
    ap.add_argument('--emb_service_url', default='http://127.0.0.1:11434')
    ap.add_argument('--emb_service_model', default='qwen3emb')
    ap.add_argument('--index_path', default='./indexes/faiss.index')
    ap.add_argument('--id_map_path', default='./indexes/id_map.json')
    ap.add_argument('--chunks_path', default='./indexes/chunks.jsonl')
    ap.add_argument('--gen_service_url', default='http://127.0.0.1:11434')
    ap.add_argument('--gen_service_model', default='med32B')
    ap.add_argument('--repeat_penalty', type=float, default=1.1)
    ap.add_argument('--top_k', type=int, default=20)
    ap.add_argument('--top_n', type=int, default=6)
    ap.add_argument('--max_new_tokens', type=int, default=512)
    ap.add_argument('--temperature', type=float, default=0.2)
    ap.add_argument('--top_p', type=float, default=0.95)
    ap.add_argument('--do_sample', action='store_true')
    args = ap.parse_args()

    # 嵌入（仅 Ollama）
    qvec = embed_query(args.query, args.emb_service_url, args.emb_service_model)

    # 检索与摘要
    hits = retrieve(args.index_path, args.id_map_path, qvec, args.top_k)
    print("[Info] Top hits summary:")
    for h in hits[:args.top_n]:
        print(f"- score={h.get('score',0.0):.4f} doc={h.get('doc_id','')} sec={h.get('section_title','')} cit={h.get('chunk_id','')}")

    chunk_db = load_chunk_texts(args.chunks_path)
    context = build_context(hits, chunk_db, args.top_n)
    print(f"[Info] Context chars = {len(context)}")

    # Prompt
    sys_prompt = (
        "你是临床指南助手。只依据下方Context回答。"
        "禁止输出任何思考过程、分析推理、计划、内心独白或 think/思考 标签。"
        "直接给出结论与要点式答案；结尾以 [CIT:chunk_id] 列出引用；若无依据请明确说明。"
    )
    user_prompt = f"问题：{args.query}\n\nContext:\n{context}"
    messages = [
        {'role':'system','content':sys_prompt},
        {'role':'user','content':user_prompt},
    ]
    prompt = apply_template(messages)

    # 生成（仅 Ollama）
    answer = generate_via_service(
        args.gen_service_url,
        args.gen_service_model,
        prompt,
        args.max_new_tokens,
        args.temperature,
        args.top_p,
        args.repeat_penalty,
    )

    print(answer)

if __name__ == '__main__':
    main()