import argparse
import json
from typing import List, Dict, Any

from medical_style import (
    reward_med_faithfulness,
    reward_med_citations,
    reward_med_format_chinese,
    reward_med_length,
    reward_med_safety,
    reward_med_total,
)


def load_jsonl(path: str, max_samples: int = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            items.append(obj)
            if max_samples is not None and len(items) >= max_samples:
                break
    return items


def as_completions_from_reference(batch: List[Dict[str, Any]]) -> List[List[Dict[str, str]]]:
    comps: List[List[Dict[str, str]]] = []
    for item in batch:
        ref = item.get('reference', '')
        comps.append([[{"content": ref}]])
    return comps


def as_completions_from_reference_with_citations(batch: List[Dict[str, Any]]) -> List[List[Dict[str, str]]]:
    comps: List[List[Dict[str, str]]] = []
    for item in batch:
        ref = item.get('reference', '')
        cits = item.get('citations', []) or []
        # 将数据集中的 citations 转为 [CIT:chunk_id] 追加到末尾
        cit_tags = ' '.join([f"[CIT:{c}]" for c in cits]) if cits else ''
        text = ref.strip()
        if cit_tags:
            text = text + '\n\n引用: ' + cit_tags
        comps.append([[{"content": text}]])
    return comps


def main():
    parser = argparse.ArgumentParser(description='Offline evaluate medical rewards on JSONL dataset.')
    parser.add_argument('--dataset', type=str, default='d:/unsloth/datasets/medical_grpo.jsonl')
    parser.add_argument('--num', type=int, default=50)
    parser.add_argument('--use_reference_as_completion', action='store_true', default=False,
                        help='Simulate completions using the reference field. Useful for offline checks.')
    parser.add_argument('--min_chars', type=int, default=100)
    parser.add_argument('--max_chars', type=int, default=800)
    parser.add_argument('--use_preds_from_dataset', action='store_true', default=False,
                        help='Use model predictions from dataset field (pred_completion/completion/answer).')
    parser.add_argument('--use_reference_with_citations', action='store_true', default=False,
                        help='Use reference text and append dataset citation tags to simulate outputs.')
    args = parser.parse_args()

    data = load_jsonl(args.dataset, max_samples=args.num)
    if not data:
        print('No data loaded. Check dataset path.')
        return

    if args.use_reference_as_completion:
        completions = as_completions_from_reference(data)
    elif args.use_reference_with_citations:
        completions = as_completions_from_reference_with_citations(data)
    else:
        if args.use_preds_from_dataset:
            completions = []
            for item in data:
                text = item.get('pred_completion') or item.get('completion') or item.get('answer') or ''
                if not text:
                    # fallback to reference if prediction absent
                    text = item.get('reference', '')
                completions.append([[{"content": text}]])
        else:
            # Fallback: use the user prompt as completion (will yield low scores)
            completions = []
            for item in data:
                messages = item.get('messages', [])
                user_msg = ''
                for m in messages:
                    if m.get('role') == 'user':
                        user_msg = m.get('content', '')
                        break
                completions.append([[{"content": user_msg}]])

    citations_list = [item.get('citations', []) for item in data]
    references_list = [item.get('reference', '') for item in data]

    f_scores = reward_med_faithfulness(completions=completions, references=references_list)
    c_scores = []
    for i in range(len(completions)):
        c_scores.extend(reward_med_citations(completions=[completions[i]], citations=citations_list[i]))
    fmt_scores = reward_med_format_chinese(completions=completions)
    len_scores = reward_med_length(completions=completions, min_chars=args.min_chars, max_chars=args.max_chars)
    safe_scores = reward_med_safety(completions=completions)
    # 使 TOTAL 与分项一致：按权重合成，并计入引文覆盖度
    w_f, w_c, w_fmt, w_len, w_safe = 0.45, 0.25, 0.20, 0.05, 0.05
    tot_scores = []
    for i in range(len(f_scores)):
        fs = f_scores[i] if i < len(f_scores) else 0.0
        cs = c_scores[i] if i < len(c_scores) else 0.0
        fm = fmt_scores[i] if i < len(fmt_scores) else 0.0
        ln = len_scores[i] if i < len(len_scores) else 0.0
        sf = safe_scores[i] if i < len(safe_scores) else 0.0
        total = (w_f * fs + w_c * cs + w_fmt * fm + w_len * ln + w_safe * sf) * 3.0
        tot_scores.append(total)

    def mean(x: List[float]) -> float:
        return sum(x) / max(len(x), 1)

    print('\nReward summary (mean over {} samples):'.format(len(data)))
    print(' - Faithfulness:', round(mean(f_scores), 3))
    print(' - Citations   :', round(mean(c_scores), 3))
    print(' - Format/CN   :', round(mean(fmt_scores), 3))
    print(' - Length      :', round(mean(len_scores), 3))
    print(' - Safety      :', round(mean(safe_scores), 3))
    print(' - TOTAL (~0..3):', round(mean(tot_scores), 3))


    idx_sorted = sorted(range(len(tot_scores)), key=lambda i: tot_scores[i])
    print('\nExamples with lowest TOTAL:')
    for i in idx_sorted[:3]:
        doc_id = data[i].get('doc_id', '')
        chunk_id = data[i].get('chunk_id', '')
        print(f' - idx={i}, total={tot_scores[i]:.3f}, doc={doc_id}, chunk={chunk_id}')


if __name__ == '__main__':
    main()