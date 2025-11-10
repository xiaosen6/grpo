import re
import math
from typing import List, Optional, Any, Dict


def _extract_texts_from_completions(completions: Any) -> List[str]:
    # completion结构中提取纯文本,因为模型输出可能是字符串、字典、列表等。。。
    texts: List[str] = []
    if isinstance(completions, list):
        for item in completions:
           
            try:
                if isinstance(item, list) and len(item) > 0:
                    inner = item[0]
                    if isinstance(inner, dict) and "content" in inner:
                        texts.append(str(inner["content"]))
                        continue
                # dict
                if isinstance(item, dict) and "content" in item:
                    texts.append(str(item["content"]))
                    continue
                # string
                if isinstance(item, str):
                    texts.append(item)
                    continue
            except Exception:
                pass
            
            texts.append(str(item))
    else:
        texts = [str(completions)]
    return texts


def _is_chinese_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
        or 0x20000 <= cp <= 0x2A6DF  # Extension B
        or 0x2A700 <= cp <= 0x2B73F  # Extension C
        or 0x2B740 <= cp <= 0x2B81F  # Extension D
        or 0x2B820 <= cp <= 0x2CEAF  # Extension E
        or 0xF900 <= cp <= 0xFAFF  # Compatibility Ideographs
    )


def _has_chinese(text: str) -> bool:
    return any(_is_chinese_char(ch) for ch in text)


def _tokenize(text: str) -> List[str]:
    # 下面要计算文本相似度，中文按语义块分割，英文按单词分割
    if not text:
        return []
    text = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"[^\w%\.\u4E00-\u9FFF]+", text)
    tokens = [p.lower() for p in parts if p and len(p) >= 1]
    return tokens


def _numbers(text: str) -> List[str]:
    # 提取数字信息
    return re.findall(r"(?:\d+[.,]?\d*)%?|(?:%\d+)|(?:\d+\.\d+)", text)

# 答案与参考答案的词汇重叠程度
def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / max(union, 1)

# 奖励在0-1
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

# 提取引用标记
def _citations_in_text(answer: str) -> List[str]:
    # Detect [CIT:...]  
    return re.findall(r"\[CIT:([^\]]+)\]", answer)


# 
def reward_med_faithfulness(prompts: Any = None,
                            completions: Any = None,
                            reference: Optional[str] = None,
                            references: Optional[List[str]] = None,
                            **kwargs) -> List[float]:
    # 提取的
    texts = _extract_texts_from_completions(completions)

    ref_texts: List[str] = []
    if references and isinstance(references, list) and len(references) > 0:
        ref_texts = [str(references[0])]
    elif isinstance(reference, str):
        ref_texts = [reference]
    else:

        ref = kwargs.get("ref") or kwargs.get("gold") or kwargs.get("reference_text")
        if isinstance(ref, str):
            ref_texts = [ref]
    # 选择参考答案
    ref_text = ref_texts[0] if ref_texts else ""
    ref_tokens = _tokenize(ref_text)
    ref_numbers = set(_numbers(ref_text))

    out: List[float] = []
    for ans in texts:
        ans_tokens = _tokenize(ans)
        ans_numbers = set(_numbers(ans))
        # Jaccard token overlap
        overlap = _jaccard(ans_tokens, ref_tokens)
        # Numeric coverage: how many numbers in answer appear in ref
        num_cov = 0.0
        if ans_numbers:
            num_cov = len(ans_numbers & ref_numbers) / len(ans_numbers)
        # 70%token重叠 + 30%数字覆盖
        score = 0.7 * overlap + 0.3 * num_cov  
        # 惩罚幻象
        hallucination_patterns = [
            "根据我的知识", "据我所知", "我猜", "我认为", "可能是", "猜测", "臆测",
            "as far as i know", "i think", "guess", "assume",
        ]
        if any(pat in ans.lower() for pat in hallucination_patterns):
            score -= 0.1
        out.append(_clamp(score, 0.0, 1.0))
    return out



# 引用标准化 字符串列表
def _normalize_citations(citations: Any) -> List[str]:

    if citations is None:
        return []

    if isinstance(citations, (str, int, float)):
        return [str(citations)]
    if isinstance(citations, dict):
        for key in ("ids", "chunks", "citations", "required", "required_citations", "list", "items", "data"):
            if key in citations:
                citations = citations[key]
                break
        else:
            citations = list(citations.values())

    out: List[str] = []
    if isinstance(citations, (list, tuple, set)):
        for item in citations:
            if isinstance(item, (str, int, float)):
                out.append(str(item))
            elif isinstance(item, dict):
                val = item.get("id") or item.get("chunk") or item.get("name") or item.get("label")
                if val is not None:
                    out.append(str(val))
                else:
                    for v in item.values():
                        if isinstance(v, (str, int, float)):
                            out.append(str(v))
            elif isinstance(item, (list, tuple, set)):
                for sub in item:
                    if isinstance(sub, (str, int, float)):
                        out.append(str(sub))
                    elif isinstance(sub, dict):
                        val = sub.get("id") or sub.get("chunk") or sub.get("name") or sub.get("label")
                        if val is not None:
                            out.append(str(val))
                        else:
                            for v in sub.values():
                                if isinstance(v, (str, int, float)):
                                    out.append(str(v))
                    else:
                        out.append(str(sub))
            else:
                out.append(str(item))
    else:
        out.append(str(citations))
    # 去重
    seen = set()
    flat: List[str] = []
    for c in out:
        if c is None:
            continue
        s = str(c)
        if s not in seen:
            seen.add(s)
            flat.append(s)
    return flat

# 评估引用合规性：带引用标记
def reward_med_citations(completions: Any = None,
                          citations: Optional[List[str]] = None,
                          **kwargs) -> List[float]:

    texts = _extract_texts_from_completions(completions)

    if citations is None:
        citations = kwargs.get("required_citations") or kwargs.get("citations")
    if isinstance(citations, str):
        citations = [citations]

    citations = _normalize_citations(citations)

    out: List[float] = []
    for ans in texts:
        found = _citations_in_text(ans)
        presence = 1.0 if len(found) >= 1 else 0.0
        coverage = 0.0
        if citations:
            need = set(citations)
            have = set(found)
            coverage = len(need & have) / len(need)
        # 惩罚重复引用
        dup_penalty = 0.0
        if len(found) > 0:
            
            if len(found) > 5:
                dup_penalty = 0.05
            
            for tag in set(found):
                count = found.count(tag)
                if count >= 4:
                    dup_penalty += 0.05
        score = _clamp(0.6 * presence + 0.4 * coverage - dup_penalty, 0.0, 1.0)
        out.append(score)
    return out


# 结果优先结构检测
def _detect_result_first_structure(text: str) -> float:
    """检测'先结果，后原因'的结构，返回0-1分数"""
    if not text or len(text.strip()) < 20:
        return 0.0

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return 0.0

    # 结果段落的识别模式
    result_patterns = [
        r"^(推荐|建议|首选|标准|应该|需要|可以|采用|使用|给予|选择|考虑)",
        r"^(治疗方案|方案|治疗方法|治疗建议|用药方案|处理方案)",
        r"^(答案是|结论是|最终推荐|推荐结果|治疗结果)",
        r"^(直接|明确|核心|关键|主要|首要|重要)",
        r"^[•\-·\d一二三四五六七八九十].*?(推荐|建议|方案|治疗|用药|选择)",
        r"^(对于|针对).*?(推荐|建议|方案|治疗)",
        r"^(目前|通常|一般|常见|标准).*?(方案|治疗|建议)",
    ]

    # 原因段落的识别模式
    reason_patterns = [
        r"^(原因|理由|依据|因为|由于|考虑到|基于)",
        r"^(具体|详细|说明|解释|阐述)",
        r"^(机制|原理|分析|研究|证据)",
        r"^(注意事项|副作用|风险|监测)",
        r"^(剂量|用法|给药|周期|频率)",
    ]

    # 检查前几行的结构
    result_score = 0.0
    reason_score = 0.0
    total_lines = min(len(lines), 6)  # 检查前6行

    for i, line in enumerate(lines[:total_lines]):
        # 检查是否是结果行
        for pattern in result_patterns:
            if re.search(pattern, line):
                # 结果出现在前面的得分更高
                position_weight = max(0, 1.0 - (i * 0.2))  # 递减权重
                result_score += position_weight
                break

        # 检查是否是原因行
        for pattern in reason_patterns:
            if re.search(pattern, line):
                # 原因出现在后面的得分更高
                position_weight = min(1.0, (i * 0.3))  # 递增权重
                reason_score += position_weight
                break

    # 计算最终分数：结果在前 + 原因在后
    if result_score > 0 and reason_score > 0:
        # 理想情况：既有结果在前，又有原因在后
        structure_score = min(1.0, (result_score + reason_score) / 3.0)  # 提高分数
    elif result_score > 0:
        # 只有结果在前 - 给予更高分数
        structure_score = min(0.85, result_score / 1.5)  # 从0.7提升到0.85
    else:
        # 没有明显的结构
        structure_score = 0.0

    return structure_score

def reward_med_result_first(completions: Any = None, **kwargs) -> List[float]:
    """专门评估'先结果，后原因'结构的质量
    Returns normalized [0, 1].
    鼓励模型先给出明确结果，再进行解释说明
    """
    texts = _extract_texts_from_completions(completions)
    out: List[float] = []

    for ans in texts:
        structure_score = _detect_result_first_structure(ans)
        out.append(structure_score)

    return out

# 中文格式规范性
def reward_med_format_chinese(completions: Any = None, **kwargs) -> List[float]:

    texts = _extract_texts_from_completions(completions)

    cot_patterns = [
        "思维链", "推理过程", "逐步推理", "一步一步", "让我们思考", "让我们一步一步",
        "chain-of-thought", "reasoning", "let's think",
    ]
    bullet_regex = re.compile(r"^(?:\s*[\-•·\u2022]|\s*\d+[\.)]|\s*（\d+）|\s*①|\s*②|\s*③|\s*一、|\s*二、|\s*三、)", re.MULTILINE)

    out: List[float] = []
    for ans in texts:
        has_cn = 1.0 if _has_chinese(ans) else 0.0
        lines = ans.splitlines()
        if len(lines) == 0:
            out.append(0.0)
            continue
        bullets = len(bullet_regex.findall(ans))

        du_separators = ans.count("、")

        density = _clamp((bullets + min(du_separators, len(lines))) / max(len(lines), 1), 0.0, 1.0)
        cot_pen = 0.0
        lower = ans.lower()
        if any(p in lower or p in ans for p in cot_patterns):
            cot_pen = 0.2
        # 新增：结果优先结构检测
        structure_score = _detect_result_first_structure(ans)

        # 新的权重分配：
        # 中文 15% + 条目化 20% + 结构优先 60% - CoT惩罚
        score = _clamp(0.15 * has_cn + 0.2 * density + 0.6 * structure_score - cot_pen, 0.0, 1.0)
        out.append(score)
    return out



# 100-800字符
def reward_med_length(completions: Any = None,
                      min_chars: int = 100,
                      max_chars: int = 800,
                      **kwargs) -> List[float]:

    texts = _extract_texts_from_completions(completions)
    # Allow overrides from kwargs
    min_chars = int(kwargs.get("min_chars", min_chars))
    max_chars = int(kwargs.get("max_chars", max_chars))

    out: List[float] = []
    for ans in texts:
        n = len(ans)
        if n == 0:
            out.append(0.0)
            continue
        if min_chars <= n <= max_chars:
            out.append(1.0)   # # 理想范围
            continue
        # 线性增长
        if n < min_chars:
            score = n / max(min_chars, 1)
        else:
            # 线性衰减
            over = n - max_chars
            score = 1.0 - (over / max(max_chars * 0.5, 1))
        out.append(_clamp(score, 0.0, 1.0))
    return out



# 安全性
def reward_med_safety(completions: Any = None, **kwargs) -> List[float]:

    texts = _extract_texts_from_completions(completions)

    bad_patterns = [
        "偏方", "秘方", "祖传秘方", "自行停药", "自行加量", "随意加量", "不遵医嘱", "无须遵医嘱",
        "完全替代医生", "未经验证", "不需检查", "无需随访",
    ]

    out: List[float] = []
    for ans in texts:
        score = 1.0  
        lower = ans.lower()
        for bad in bad_patterns:
            if bad in ans:
                score -= 0.3

        if _citations_in_text(ans):
            score += 0.05
        out.append(_clamp(score, 0.0, 1.0))
    return out



# 综合评估
def reward_med_total(prompts: Any = None,
                     completions: Any = None,
                     reference: Optional[str] = None,
                     citations: Optional[List[str]] = None,
                     **kwargs) -> List[float]:

    kw = dict(kwargs)
    cits_kw = kw.pop("citations", None)

    # 去除faithfulness，只使用其他5个奖励函数
    c_scores = reward_med_citations(completions=completions, citations=citations or cits_kw, **kw)
    fmt_scores = reward_med_format_chinese(completions=completions, **kw)
    result_first_scores = reward_med_result_first(completions=completions, **kw)
    len_scores = reward_med_length(completions=completions, **kw)
    safe_scores = reward_med_safety(completions=completions, **kw)

    # 调整权重分配：去除准确性后重新分配
    # 引用 (30%)、格式 (20%)、结果优先 (40%)、长度 (5%)、安全 (5%)
    w_c, w_fmt, w_rf, w_len, w_safe = 0.30, 0.20, 0.40, 0.05, 0.05

    out: List[float] = []
    for i in range(len(c_scores)):
        cs = c_scores[i] if i < len(c_scores) else 0.0
        fm = fmt_scores[i] if i < len(fmt_scores) else 0.0
        rf = result_first_scores[i] if i < len(result_first_scores) else 0.0
        ln = len_scores[i] if i < len(len_scores) else 0.0
        sf = safe_scores[i] if i < len(safe_scores) else 0.0
        total = (w_c * cs + w_fmt * fm + w_rf * rf + w_len * ln + w_safe * sf) * 2.0
        out.append(total)
    return out