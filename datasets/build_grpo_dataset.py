import os
import re
import json
import argparse
import random
from typing import List, Dict, Any, Tuple

"""
离线 GRPO 数据集构建脚本
- 输入: indexes/chunks.jsonl （由 rag_build_index.py 生成的分块文件）
- 输出: datasets/medical_grpo.jsonl （用于 GRPO 训练的 JSONL 数据集）

每条样本结构:
{
  "messages": [
    {"role": "system", "content": "你是临床指南助手。只依据下方Context回答；禁止捏造或输出思维链；以要点式中文简洁作答。若Context不足请说明。"},
    {"role": "user", "content": "问题：...\n要求：避免编造，条理化要点，末尾添加 [CIT:chunk_id]\n\nContext:\n..."}
  ],
  "reference": "与Context同源的提炼/原文片段，用于奖励对齐",
  "citations": ["chunk_id"],
  "doc_id": "...",
  "section_title": "...",
  "chunk_id": "..."
}

构造策略：
- 每个分块生成 1 条问题；优先根据关键词匹配生成主题问题，否则使用通用「本节要点」问题。
- 保持离线，无需任何外部服务或网络。
- 适度限制 context/reference 长度，避免超长样本影响训练效率。
"""

KEYWORD_QUESTIONS: List[Tuple[List[str], str]] = [
    (["一线", "首选"], "{disease}一线治疗方案有哪些？"),
    (["二线"], "{disease}二线治疗方案有哪些？"),
    (["诊断标准", "诊断依据", "诊断"], "{disease}的诊断标准是什么？"),
    (["适应证", "适应症"], "{disease}的适应证是什么？"),
    (["禁忌", "禁忌症"], "{disease}的禁忌症有哪些？"),
    (["分期"], "{disease}的分期依据与要点是什么？"),
    (["剂量", "用药", "给药", "方案"], "{disease}的用药方案与剂量如何？"),
    (["随访", "监测", "观察"], "{disease}的随访与监测建议是什么？"),
    (["不良反应", "毒性"], "{disease}不良反应管理建议是什么？"),
]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # 尝试宽容处理
                continue
            data.append(obj)
    return data


def normalize_whitespace(text: str) -> str:
    # 合并多余空白，去除控制字符
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def trim_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def infer_disease(doc_id: str) -> str:
    # 根据文件名粗略推断疾病/主题名
    base = os.path.basename(doc_id)
    base = re.sub(r"\.(md|MD)$", "", base)
    base = base.replace("_", " ")
    # 去掉年份/版本/组织等常见噪声
    base = re.sub(r"\b(20\d{2}|19\d{2})\b", "", base)
    base = re.sub(r"(版|年|指南|诊疗|共识|NCCN|CSCO|中国|专家|手册|工作手册|推荐|实践|临床|方案)", "", base)
    base = normalize_whitespace(base)
    if not base:
        return os.path.basename(doc_id)
    return base


def choose_keyword_question(section_title: str, text: str, disease: str) -> str:
    # 优先在标题里匹配，其次在正文里匹配
    hay_title = section_title or ""
    hay_text = text or ""
    for keys, q_tpl in KEYWORD_QUESTIONS:
        for k in keys:
            if (k in hay_title) or (k in hay_text):
                return q_tpl.format(disease=disease)
    return ""


def build_entry(chunk: Dict[str, Any], ref_max_chars: int) -> Dict[str, Any]:
    doc_id = chunk.get("doc_id") or chunk.get("document_id") or ""
    section_title = chunk.get("section_title") or chunk.get("title") or ""
    chunk_id = chunk.get("chunk_id") or chunk.get("id") or ""
    text = chunk.get("text") or chunk.get("content") or ""

    disease = infer_disease(doc_id or "")
    keyword_q = choose_keyword_question(section_title, text, disease)
    if keyword_q:
        question = keyword_q
    else:
        # 通用问题：指向本节要点
        if section_title:
            question = f"针对{disease}，“{section_title}”的核心要点是什么？"
        else:
            question = f"针对{disease}，本节的核心要点是什么？"

    # 清理与裁剪
    ctx = normalize_whitespace(text)
    reference = trim_text(ctx, ref_max_chars)

    system_prompt = (
        "你是临床指南助手。只依据下方Context回答；禁止捏造或输出思维链；"
        "以要点式中文简洁作答。若Context不足请说明。"
    )
    user_prompt = (
        f"问题：{question}\n"
        f"要求：避免编造，条理化要点，末尾添加 [CIT:{chunk_id}]\n\n"
        f"Context:\n{reference}"
    )

    entry = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "reference": reference,
        "citations": [chunk_id] if chunk_id else [],
        "doc_id": doc_id,
        "section_title": section_title,
        "chunk_id": chunk_id,
    }
    return entry


def read_md(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def normalize_text_md(t: str) -> str:
    t = t.replace("\u3000", " ").strip()
    return re.sub(r"\n{3,}", "\n\n", t)


def split_by_headers(text: str) -> List[Tuple[str, str]]:
    lines = text.split("\n")
    chunks = []
    current_title = None
    buf: List[str] = []
    for ln in lines:
        if re.match(r'^#{1,6}\\s', ln):
            if buf:
                chunks.append((current_title, "\n".join(buf).strip()))
                buf = []
            current_title = ln.lstrip('#').strip()
        else:
            buf.append(ln)
    if buf:
        chunks.append((current_title, "\n".join(buf).strip()))
    return chunks


def size_split(title: str, body: str, chunk_size: int, overlap: int) -> List[Tuple[str, str]]:
    body = normalize_text_md(body)
    segs: List[Tuple[str, str]] = []
    i = 0
    while i < len(body):
        j = min(i + chunk_size, len(body))
        seg = body[i:j]
        segs.append((title or "", seg))
        if j == len(body):
            break
        i = max(j - overlap, i + 1)
    return segs


def make_chunks(corpus_dir: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    all_files: List[str] = []
    for root, _, files in os.walk(corpus_dir):
        for fn in files:
            if fn.lower().endswith('.md'):
                all_files.append(os.path.join(root, fn))
    for path in all_files:
        fn = os.path.basename(path)
        text = normalize_text_md(read_md(path))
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
    return out


def main():
    ap = argparse.ArgumentParser(description="离线构建 GRPO 数据集(JSONL)")
    ap.add_argument("--chunks_path", type=str, default=os.path.join("indexes", "chunks.jsonl"),
                    help="rag_build_index 生成的分块文件路径")
    ap.add_argument("--out_path", type=str, default=os.path.join("datasets", "medical_grpo.jsonl"),
                    help="输出 JSONL 数据集路径")
    ap.add_argument("--max_samples_per_doc", type=int, default=120,
                    help="每个文档最多输出的样本条数")
    ap.add_argument("--min_chunk_chars", type=int, default=300,
                    help="跳过过短分块，最小字符数阈值")
    ap.add_argument("--ref_max_chars", type=int, default=1600,
                    help="Context/Reference 最大字符数，避免过长")
    ap.add_argument("--sample_ratio", type=float, default=1.0,
                    help="每个文档抽样比例(0-1)，用于控制数据规模")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    ap.add_argument("--corpus_dir", type=str, default=os.path.join(".", "临床指南-md"),
                    help="若缺少 chunks.jsonl，直接从该目录读取 Markdown 并分块")
    ap.add_argument("--chunk_size_chars", type=int, default=1500, help="分块大小(字符)")
    ap.add_argument("--overlap_chars", type=int, default=200, help="分块重叠(字符)")

    args = ap.parse_args()
    random.seed(args.seed)

    # 若存在 chunks.jsonl，优先使用；否则从语料目录直接构建分块
    if os.path.exists(args.chunks_path):
        chunks = load_jsonl(args.chunks_path)
        if not chunks:
            raise RuntimeError("分块数据为空，无法构建数据集")
    else:
        print(f"[Info] 未找到分块文件: {args.chunks_path}\n[Info] 改为直接从 {args.corpus_dir} 读取 Markdown 并分块…")
        chunks = make_chunks(args.corpus_dir, args.chunk_size_chars, args.overlap_chars)
        if not chunks:
            raise RuntimeError("从语料目录读取失败或无有效分块，无法构建数据集")

    # 按文档分组
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for c in chunks:
        doc_id = c.get("doc_id") or c.get("document_id") or "UNKNOWN_DOC"
        by_doc.setdefault(doc_id, []).append(c)

    # 生成样本
    total_written = 0
    total_docs = len(by_doc)

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as wf:
        for doc_id, doc_chunks in by_doc.items():
            # 抽样 & 过滤
            filtered = [c for c in doc_chunks if len((c.get("text") or c.get("content") or "")) >= args.min_chunk_chars]
            if not filtered:
                continue

            # 抽样比例控制
            k = int(len(filtered) * max(0.0, min(args.sample_ratio, 1.0)))
            if k <= 0:
                continue
            sampled = filtered if k >= len(filtered) else random.sample(filtered, k)

            # 每文档上限控制
            sampled = sampled[:args.max_samples_per_doc]

            for c in sampled:
                entry = build_entry(c, args.ref_max_chars)
                wf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                total_written += 1

    print(f"完成：共 {total_docs} 个文档，输出 {total_written} 条样本 -> {args.out_path}")


if __name__ == "__main__":
    main()