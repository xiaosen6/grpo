import os, re, json, argparse
import torch, numpy as np
import requests
from transformers import AutoTokenizer, AutoModel
import faiss
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

def read_md(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def normalize_text(t):
    t = t.replace('\u3000', ' ').strip()
    return re.sub(r"\n{3,}", "\n\n", t)

def split_by_headers(text):
    lines = text.split('\n')
    chunks = []
    current_title = None
    buf = []
    for ln in lines:
        if re.match(r'^#{1,6}\\s', ln):
            if buf:
                chunks.append((current_title, '\n'.join(buf).strip()))
                buf = []
            current_title = ln.lstrip('#').strip()
        else:
            buf.append(ln)
    if buf:
        chunks.append((current_title, '\n'.join(buf).strip()))
    return chunks

def size_split(title, body, chunk_size, overlap):
    body = normalize_text(body)
    segs = []
    i = 0
    while i < len(body):
        j = min(i + chunk_size, len(body))
        seg = body[i:j]
        segs.append((title, seg))
        if j == len(body):
            break
        i = max(j - overlap, i + 1)
    return segs

def make_chunks(corpus_dir, chunk_size, overlap):
    out = []
    all_files = []
    for root, _, files in os.walk(corpus_dir):
        for fn in files:
            if fn.lower().endswith('.md'):
                all_files.append(os.path.join(root, fn))
    if len(all_files) == 0:
        print(f"[Info] No Markdown files found in {corpus_dir}.")
        return out
    iterator = tqdm(all_files, desc="Chunking Markdown", unit="file") if tqdm else all_files
    for path in iterator:
        fn = os.path.basename(path)
        text = read_md(path)
        text = normalize_text(text)
        parts = split_by_headers(text)
        for idx, (title, body) in enumerate(parts):
            if not body or len(body) < 50:
                continue
            segs = size_split(title or '', body, chunk_size, overlap)
            for k, (t, seg) in enumerate(segs):
                out.append({
                    'chunk_id': f"{fn}#{idx}:{k}",
                    'doc_id': fn,
                    'section_title': t,
                    'text': seg,
                })
    print(f"[Info] Chunked {len(all_files)} files into {len(out)} segments.")
    return out

def mean_pool(last_hidden_state, attn_mask):
    mask = attn_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts

def embed_texts(model_dir, texts, device, max_len=1024, batch_size=16, service_url=None, service_model=None):
    # Prefer local embedding service (e.g., Ollama) when provided
    if service_url:
        print(f"[Info] Embedding {len(texts)} chunks via service {service_model or 'qwen3emb'} @ {service_url} ...")
        vecs = []
        dim = None
        iterator = tqdm(texts, desc="Embedding via service", unit="chunk") if tqdm else texts
        for t in iterator:
            try:
                r = requests.post(
                    f"{service_url}/api/embeddings",
                    json={"model": service_model or "qwen3emb", "prompt": t},
                    timeout=60,
                )
                r.raise_for_status()
                v = np.array(r.json()["embedding"], dtype=np.float32)
                n = np.linalg.norm(v)
                if n > 0:
                    v = v / n
                if dim is None:
                    dim = v.shape[0]
                vecs.append(v)
            except Exception:
                if dim is None:
                    dim = 2560  # fallback to known Qwen3-Embedding dimension
                vecs.append(np.zeros((dim,), dtype=np.float32))
        return np.stack(vecs, axis=0)

    # Fallback to local HF encoder
    print(f"[Info] Embedding {len(texts)} chunks via local HF model {model_dir} ...")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    mdl = AutoModel.from_pretrained(model_dir, local_files_only=True)
    mdl.eval().to(device)
    vecs = []
    with torch.no_grad():
        iterator = range(0, len(texts), batch_size)
        if tqdm:
            iterator = tqdm(iterator, desc="Embedding via HF", unit="batch")
        for i in iterator:
            batch = texts[i:i+batch_size]
            enc = tok(batch, return_tensors='pt', truncation=True, max_length=max_len, padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = mdl(**enc)
            pooled = mean_pool(out.last_hidden_state, enc['attention_mask'])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vecs.append(pooled.cpu())
    return torch.cat(vecs, dim=0).numpy()

def build_index(embs, dim, out_path):
    index = faiss.IndexFlatIP(dim)
    index.add(embs.astype('float32'))
    faiss.write_index(index, out_path)

def save_jsonl(rows, path):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus_dir', default='./lin')
    ap.add_argument('--emb_model_dir', default='/models/qwen3emb')
    ap.add_argument('--emb_service_url', default='http://127.0.0.1:11434')
    ap.add_argument('--emb_service_model', default='qwen3emb')
    ap.add_argument('--out_dir', default='./indexes')
    ap.add_argument('--chunk_size_chars', type=int, default=1500)
    ap.add_argument('--overlap_chars', type=int, default=200)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--max_len', type=int, default=1024)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    chunks = make_chunks(args.corpus_dir, args.chunk_size_chars, args.overlap_chars)
    texts = [c['text'] for c in chunks]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    embs = embed_texts(
        args.emb_model_dir, texts, device, args.max_len, args.batch_size,
        service_url=args.emb_service_url, service_model=args.emb_service_model
    )
    dim = embs.shape[1]
    index_path = os.path.join(args.out_dir, 'faiss.index')
    print(f"[Info] Building FAISS index (dim={dim}) -> {index_path}")
    build_index(embs, dim, index_path)

    id_map = {i: {'chunk_id': c['chunk_id'], 'doc_id': c['doc_id'], 'section_title': c['section_title']} for i, c in enumerate(chunks)}
    with open(os.path.join(args.out_dir, 'id_map.json'), 'w', encoding='utf-8') as f:
        json.dump(id_map, f, ensure_ascii=False)
    save_jsonl(chunks, os.path.join(args.out_dir, 'chunks.jsonl'))
    print(f"Built index with {len(chunks)} chunks. Dim={dim}")

if __name__ == '__main__':
    main()