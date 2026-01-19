from __future__ import annotations
import numpy as np


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    '''
    Precision@K for binary classification using probability ranking.
    Assumes higher score -> more likely positive (P)
    '''
    if k <= 0:
        raise ValueError('k must be > 0')
    
    k = min(k, len(y_true))
    idx = np.argsort(-y_score)[:k]
    return float(np.mean(y_true[idx] == 1))


def short_precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    '''
    "Short precision@K" = among tje lowest-probability names, how often was y=0.
    Equivalent to precision@K on the negative class.
    '''
    if k <= 0:
        raise ValueError('k must be > 0')
    
    k = min(k, len(y_true))
    idx = np.argsort(y_score)[:k]
    return float(np.mean(y_true[idx] == 0))