"""Stage 1 - model selection. Grid-searches LDA, NMF and BERTopic over K topics and random seeds.

All models are scored identically: top-10 words per topic, gensim C_v and C_NPMI coherence on the same
harmonized corpus + dictionary, topic diversity (unique top-10 words / total), and stability across seeds
(mean best-match Jaccard of topic word sets between runs with different seeds).

Usage:  python tune_models.py            -> outputs/final/model_grid_runs.csv, model_grid_summary.csv, model_selection.png
"""
import itertools
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from preprocess import BOILERPLATE, load_corpus

# silence library deprecation notices only; convergence warnings from NMF/LDA stay visible
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
OUT = Path(__file__).parent / "outputs" / os.environ.get("TOPIC_OUT", "final")  # TOPIC_OUT: output subfolder
OUT.mkdir(parents=True, exist_ok=True)
K_RANGE = range(3, 16)
SEEDS = [11, 22, 33, 44, 55]
TOP_N = 10
NO_BELOW, NO_ABOVE = 3, 0.5  # word must appear in >=3 papers and in <=50% of papers
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"

# ---------------------------------------------------------------- shared corpus
df, raw, tokens, *_ = load_corpus()
dictionary = Dictionary(tokens)
dictionary.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=None)
tokens = [[t for t in doc if t in dictionary.token2id] for doc in tokens]
bow = [dictionary.doc2bow(d) for d in tokens]
vocab = [dictionary[i] for i in range(len(dictionary))]
docs_str = [" ".join(d) for d in tokens]
print(f"docs={len(tokens)}  vocab={len(vocab)}  mean tokens/doc={np.mean([len(d) for d in tokens]):.1f}")


def score(topics):
    cv = CoherenceModel(topics=topics, texts=tokens, dictionary=dictionary, coherence="c_v",
                        topn=TOP_N, processes=1).get_coherence()
    npmi = CoherenceModel(topics=topics, texts=tokens, dictionary=dictionary, coherence="c_npmi",
                          topn=TOP_N, processes=1).get_coherence()
    div = len({w for t in topics for w in t}) / (len(topics) * TOP_N)
    return cv, npmi, div


def stability(runs):
    """Mean over seed pairs of the mean Jaccard similarity between optimally matched topics."""
    vals = []
    for a, b in itertools.combinations(runs, 2):
        sim = np.array([[len(set(x) & set(y)) / len(set(x) | set(y)) for y in b] for x in a])
        r, c = linear_sum_assignment(-sim)
        vals.append(sim[r, c].mean())
    return float(np.mean(vals))


# ---------------------------------------------------------------- models (each returns top-N word lists)
def fit_lda(k, seed):
    lda = LdaModel(corpus=bow, id2word=dictionary, num_topics=k, random_state=seed, passes=50,
                   iterations=400, alpha="auto", eta="auto", eval_every=None, chunksize=len(bow))
    return [[w for w, _ in lda.show_topic(i, topn=TOP_N)] for i in range(k)]


tfidf = TfidfVectorizer(vocabulary=vocab, tokenizer=str.split, preprocessor=None, lowercase=False,
                        token_pattern=None, sublinear_tf=True)
X_tfidf = tfidf.fit_transform(docs_str)
tfidf_vocab = tfidf.get_feature_names_out()


def fit_nmf(k, seed):
    nmf = NMF(n_components=k, init="nndsvdar", random_state=seed, max_iter=2000, beta_loss="frobenius")
    nmf.fit(X_tfidf)
    return [[tfidf_vocab[i] for i in row.argsort()[::-1][:TOP_N]] for row in nmf.components_]


_emb = None


def embeddings():
    global _emb
    if _emb is None:
        from sentence_transformers import SentenceTransformer
        texts = [f"{r.Title}. {BOILERPLATE.sub('', str(r.Abstract)).strip()}" for r in df.itertuples()]
        _emb = SentenceTransformer(EMBED_MODEL).encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return _emb


def fit_bertopic(k, seed):
    from bertopic import BERTopic
    from sklearn.cluster import KMeans
    from umap import UMAP
    # BERTopic strips "_" from documents, so harmonized compound terms are passed as opaque ids and mapped back
    ids = {w: f"w{i}" for i, w in enumerate(vocab)}
    back = {v: k_ for k_, v in ids.items()}
    coded = [" ".join(ids[t] for t in d) for d in tokens]
    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=KMeans(n_clusters=k, random_state=seed, n_init=10),
        vectorizer_model=CountVectorizer(vocabulary=list(ids.values()), tokenizer=str.split, lowercase=False,
                                         token_pattern=None),
        top_n_words=TOP_N, calculate_probabilities=False, verbose=False)
    model.fit(coded, embeddings=embeddings())
    return [[back[w] for w, _ in model.get_topic(i)[:TOP_N] if w in back] for i in range(k)]


MODELS = {"LDA": fit_lda, "NMF": fit_nmf, "BERTopic": fit_bertopic}

if __name__ == "__main__":
    rows, words = [], {}
    for name, fit in MODELS.items():
        for k in K_RANGE:
            runs = []
            for seed in SEEDS:
                topics = fit(k, seed)
                runs.append(topics)
                cv, npmi, div = score(topics)
                rows.append(dict(model=name, k=k, seed=seed, c_v=cv, c_npmi=npmi, diversity=div))
            words[(name, k)] = runs
            stab = stability(runs)
            for r in rows[-len(SEEDS):]:
                r["stability"] = stab
            sub = pd.DataFrame(rows[-len(SEEDS):])
            print(f"{name:8s} K={k:2d}  c_v={sub.c_v.mean():.4f}±{sub.c_v.std():.4f}  "
                  f"npmi={sub.c_npmi.mean():.4f}  div={sub.diversity.mean():.3f}  stab={stab:.3f}", flush=True)

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(OUT / "model_grid_runs.csv", index=False)
    summ = (runs_df.groupby(["model", "k"])
            .agg(c_v_mean=("c_v", "mean"), c_v_sd=("c_v", "std"), c_npmi_mean=("c_npmi", "mean"),
                 c_npmi_sd=("c_npmi", "std"), diversity_mean=("diversity", "mean"), stability=("stability", "first"))
            .reset_index())
    summ["topic_quality"] = summ.c_npmi_mean * summ.diversity_mean  # Dieng et al. (2020) TQ = NPMI x diversity
    summ.round(4).to_csv(OUT / "model_grid_summary.csv", index=False)
    pd.DataFrame([{"model": m, "k": k, "seed": SEEDS[i], "topic": j + 1, "top_words": ", ".join(t)}
                  for (m, k), runs in words.items() for i, run in enumerate(runs) for j, t in enumerate(run)]
                 ).to_csv(OUT / "model_grid_topic_words.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, (col, sd, title) in zip(axes, [("c_v_mean", "c_v_sd", "Coherence C_v"),
                                          ("c_npmi_mean", "c_npmi_sd", "Coherence NPMI"),
                                          ("diversity_mean", None, "Topic diversity"),
                                          ("stability", None, "Stability across seeds")]):
        for name, g in summ.groupby("model"):
            ax.plot(g.k, g[col], marker="o", label=name)
            if sd:
                ax.fill_between(g.k, g[col] - g[sd], g[col] + g[sd], alpha=0.15)
        ax.set_title(title); ax.set_xlabel("Number of topics (K)"); ax.grid(alpha=0.3)
    axes[0].legend()
    plt.tight_layout()
    fig.savefig(OUT / "model_selection.png", dpi=200)
    print("\nsaved:", OUT)
