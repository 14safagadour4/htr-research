"""CER / WER / exact-match metrics for Chinese OCR."""
from typing import List
import numpy as np

def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b): a, b = b, a
    if len(b) == 0: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def compute_cer(preds: List[str], refs: List[str]) -> float:
    total_dist = sum(levenshtein(p, r) for p, r in zip(preds, refs))
    total_len = sum(len(r) for r in refs)
    return total_dist / total_len if total_len else 0.0

def compute_exact_match(preds: List[str], refs: List[str]) -> float:
    hits = sum(p.strip() == r.strip() for p, r in zip(preds, refs))
    return hits / len(refs) if refs else 0.0

def compute_wer(preds: List[str], refs: List[str]) -> float:
    # For Chinese, WER = CER on characters. Reported for completeness.
    return compute_cer(preds, refs)