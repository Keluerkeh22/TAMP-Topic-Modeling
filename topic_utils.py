"""Shared NMF fitting and term-folding steps, used by final_model.py and supplementary.py."""
import itertools

import numpy as np
from nltk.stem import PorterStemmer
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF

import tune_models as T
from preprocess import display

_stem = PorterStemmer().stem


def match_sim(a, b):
    """Mean Jaccard similarity of optimally matched topic word lists."""
    sim = np.array([[len(set(x) & set(y)) / len(set(x) | set(y)) for y in b] for x in a])
    r, c = linear_sum_assignment(-sim)
    return sim[r, c].mean()


def fit_nmf_representative(k):
    """Fit NMF with every seed; keep the run that agrees best with the others. Topics ordered by size."""
    fits = []
    for seed in T.SEEDS:
        nmf = NMF(n_components=k, init="nndsvdar", random_state=seed, max_iter=2000, beta_loss="frobenius")
        W = nmf.fit_transform(T.X_tfidf)
        top = [[T.tfidf_vocab[i] for i in row.argsort()[::-1][:T.TOP_N]] for row in nmf.components_]
        fits.append((seed, nmf, W, top))
    agreement = [np.mean([match_sim(f[3], g[3]) for g in fits if g is not f]) for f in fits]
    seed, nmf, W, _ = fits[int(np.argmax(agreement))]
    H = nmf.components_
    theta = W / np.where(W.sum(1, keepdims=True) == 0, 1, W.sum(1, keepdims=True))
    order = np.argsort(-np.bincount(theta.argmax(1), minlength=k), kind="stable")
    H, W, theta = H[order], W[:, order], theta[:, order]
    assert (W.sum(1) > 0).all(), "a paper has no topic weight"
    return dict(seed=seed, agreement=dict(zip(T.SEEDS, agreement)), H=H, W=W, theta=theta,
                dominant=theta.argmax(1))


def repeat_reason(a, b):
    pa, pb = a.split("_"), b.split("_")
    if "_" not in a + b and _stem(a) == _stem(b):
        return "same stem"
    if (len(pa) == 1 and a in pb) or (len(pb) == 1 and b in pa):
        return "word contained in compound term"
    return None


def find_repeats(term_lists):
    return [{"topic": k + 1, "term_a": display(a), "term_b": display(b), "reason": r}
            for k, terms in enumerate(term_lists) for a, b in itertools.combinations(terms, 2)
            if (r := repeat_reason(a, b))]


def raw_top_terms(H, n):
    return [[T.tfidf_vocab[i] for i in row.argsort()[::-1][:n]] for row in H]


def fold_terms(H, n_words):
    """Reported term lists: a single word that also occurs inside a compound term of the same topic's top list
    is folded into that compound (weights summed, list re-sorted by weight) and the list is refilled."""
    topic_terms, topic_weights, folds = [], [], []
    for k, row in enumerate(H):
        ranked = [(T.tfidf_vocab[i], float(row[i])) for i in row.argsort()[::-1]]
        n = n_words
        while True:
            top = dict(ranked[:n])
            order_ = list(top)
            merged = {}
            for w in order_:
                host = next((c for c in order_ if "_" in c and "_" not in w and w in c.split("_")), None)
                if host:
                    merged[w] = host
            terms = [w for w in order_ if w not in merged]
            if len(terms) >= n_words or n >= len(ranked):
                break
            n += 1
        weight = {w: top[w] for w in terms}
        for w, host in merged.items():
            weight[host] += top[w]
            folds.append({"topic": k + 1, "word folded": w, "into compound term": display(host),
                          "word weight": round(top[w], 5)})
        terms = sorted(terms, key=lambda w: -weight[w])[:n_words]
        topic_terms.append(terms)
        topic_weights.append([weight[w] for w in terms])
    repeats = find_repeats(topic_terms)
    assert not repeats, f"reported topic terms still contain repetitions: {repeats}"
    return topic_terms, topic_weights, folds
