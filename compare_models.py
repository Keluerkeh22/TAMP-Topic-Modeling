"""Stage 1b - side-by-side LDA vs NMF vs BERTopic on the same corpus (run after tune_models.py).

For every model:
  * K = the K with the highest topic quality (NPMI x diversity) for that model in model_grid_summary.csv
  * final run = the seed whose topics agree best with the other seeds (most representative, not cherry-picked)
Then the models are fitted again at ONE common K (the K selected for the best model) and compared:
  * paper-level agreement: adjusted Rand index (ARI) and normalized mutual information (NMI) of dominant topics
  * topic-level agreement: mean Jaccard of optimally matched top-10 word sets

Usage:  TOPIC_DATA=... TOPIC_OUT=... python compare_models.py   -> <OUT>/Model_Comparison.xlsx, model_comparison_*.png
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models import LdaModel
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import tune_models as T
from preprocess import display
from topic_utils import match_sim

OUT = T.OUT
TOP_WORDS = 10


# ---------------------------------------------------------------- fitters: (top word lists, doc-topic matrix, word weights)
def fit_lda(k, seed):
    lda = LdaModel(corpus=T.bow, id2word=T.dictionary, num_topics=k, random_state=seed, passes=50,
                   iterations=400, alpha="auto", eta="auto", eval_every=None, chunksize=len(T.bow))
    theta = np.zeros((len(T.bow), k))
    for d, doc in enumerate(T.bow):
        for t, p in lda.get_document_topics(doc, minimum_probability=0.0):
            theta[d, t] = p
    shown = [lda.show_topic(i, topn=TOP_WORDS) for i in range(k)]
    return [[w for w, _ in t] for t in shown], theta, [[float(p) for _, p in t] for t in shown]


def fit_nmf(k, seed):
    nmf = NMF(n_components=k, init="nndsvdar", random_state=seed, max_iter=2000, beta_loss="frobenius")
    W = nmf.fit_transform(T.X_tfidf)
    theta = W / np.where(W.sum(1, keepdims=True) == 0, 1, W.sum(1, keepdims=True))
    top = [row.argsort()[::-1][:TOP_WORDS] for row in nmf.components_]
    return ([[T.tfidf_vocab[i] for i in idx] for idx in top], theta,
            [[float(row[i]) for i in idx] for row, idx in zip(nmf.components_, top)])


def fit_bertopic(k, seed):
    from bertopic import BERTopic
    from sklearn.cluster import KMeans
    from umap import UMAP
    ids = {w: f"w{i}" for i, w in enumerate(T.vocab)}
    back = {v: k_ for k_, v in ids.items()}
    coded = [" ".join(ids[t] for t in d) for d in T.tokens]
    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=KMeans(n_clusters=k, random_state=seed, n_init=10),
        vectorizer_model=CountVectorizer(vocabulary=list(ids.values()), tokenizer=str.split, lowercase=False,
                                         token_pattern=None),
        top_n_words=TOP_WORDS, calculate_probabilities=False, verbose=False)
    labels, _ = model.fit_transform(coded, embeddings=T.embeddings())
    theta = np.eye(k)[np.asarray(labels)]  # k-means gives hard assignments
    shown = [[(back[w], float(s)) for w, s in model.get_topic(i)[:TOP_WORDS] if w in back] for i in range(k)]
    return [[w for w, _ in t] for t in shown], theta, [[s for _, s in t] for t in shown]


FITTERS = {"LDA": fit_lda, "NMF": fit_nmf, "BERTopic": fit_bertopic}


def fit_representative(name, k):
    fits = [(s, *FITTERS[name](k, s)) for s in T.SEEDS]
    agree = [np.mean([match_sim(f[1], g[1]) for g in fits if g is not f]) for f in fits]
    seed, topics, theta, weights = fits[int(np.argmax(agree))]
    order = np.argsort(-np.bincount(theta.argmax(1), minlength=k), kind="stable")  # topics ordered by size
    return seed, [topics[i] for i in order], theta[:, order], [weights[i] for i in order]


if __name__ == "__main__":
    # ---------------------------------------------------------------- 1. selection per model
    summ = pd.read_csv(OUT / "model_grid_summary.csv")
    ranking = (summ.groupby("model").agg(mean_c_v=("c_v_mean", "mean"), mean_npmi=("c_npmi_mean", "mean"),
                                         mean_diversity=("diversity_mean", "mean"), mean_stability=("stability", "mean"),
                                         mean_topic_quality=("topic_quality", "mean"))
               .sort_values("mean_c_v", ascending=False))
    best_model = ranking.index[0]
    best_k = {m: int(g.loc[g.topic_quality.idxmax(), "k"]) for m, g in summ.groupby("model")}
    common_k = best_k[best_model]
    print(ranking.round(4).to_string(), "\nbest K per model:", best_k, "| common K:", common_k, flush=True)

    # ---------------------------------------------------------------- 2. fit each model at its own K and at the common K
    results, sel_rows, topic_rows = {}, [], []
    for name in FITTERS:
        for label, k in [("own K", best_k[name]), ("common K", common_k)]:
            if label == "common K" and k == best_k[name]:
                results[(name, "common K")] = results[(name, "own K")]
                continue
            seed, topics, theta, _ = fit_representative(name, k)
            results[(name, label)] = (seed, topics, theta)
            cv, npmi, div = T.score(topics)
            row = summ[(summ.model == name) & (summ.k == k)].iloc[0]
            sel_rows.append({"Model": name, "Fit": label, "K": k, "Representative seed": seed,
                             "C_v (this run)": cv, "NPMI (this run)": npmi, "Diversity (this run)": div,
                             "C_v mean over seeds": row.c_v_mean, "NPMI mean over seeds": row.c_npmi_mean,
                             "Stability across seeds": row.stability, "Topic quality (NPMI x div)": row.topic_quality})
            dominant = theta.argmax(1)
            for i, t in enumerate(topics):
                topic_rows.append({"Model": name, "Fit": label, "K": k, "Topic": i + 1,
                                   "Papers (dominant)": int((dominant == i).sum()),
                                   "Top 10 terms": "; ".join(display(w) for w in t)})
            print(f"{name:8s} {label:8s} K={k:2d} seed={seed}  c_v={cv:.4f} npmi={npmi:.4f} div={div:.3f}", flush=True)

    sel_df = pd.DataFrame(sel_rows).round(4)
    topics_df = pd.DataFrame(topic_rows)

    # ---------------------------------------------------------------- 3. cross-model agreement at the common K
    agree_rows = []
    for a, b in itertools.combinations(FITTERS, 2):
        _, ta, tha = results[(a, "common K")]
        _, tb, thb = results[(b, "common K")]
        da, db = tha.argmax(1), thb.argmax(1)
        agree_rows.append({"Model A": a, "Model B": b, "K": common_k,
                           "ARI (paper assignments)": adjusted_rand_score(da, db),
                           "NMI (paper assignments)": normalized_mutual_info_score(da, db),
                           "Matched topic word overlap (Jaccard)": match_sim(ta, tb)})
    agree_df = pd.DataFrame(agree_rows).round(4)
    print("\n" + agree_df.to_string(index=False))

    # topic correspondence: every topic of the best model, its best-matching topic in the other two models
    ref_topics, ref_theta = results[(best_model, "common K")][1:]
    corr_rows = []
    for other in [m for m in FITTERS if m != best_model]:
        _, ot, oth = results[(other, "common K")]
        sim = np.array([[len(set(x) & set(y)) / len(set(x) | set(y)) for y in ot] for x in ref_topics])
        r, c = linear_sum_assignment(-sim)
        dr, do = ref_theta.argmax(1), oth.argmax(1)
        for i, j in zip(r, c):
            in_ref = dr == i
            corr_rows.append({f"{best_model} topic": i + 1, f"{best_model} terms": "; ".join(display(w) for w in ref_topics[i][:6]),
                              "Other model": other, "Matched topic": j + 1,
                              "Matched terms": "; ".join(display(w) for w in ot[j][:6]),
                              "Shared top-10 terms": len(set(ref_topics[i]) & set(ot[j])),
                              f"% of {best_model} topic papers also grouped together": round(100 * (do[in_ref] == j).mean(), 1)
                              if in_ref.any() else np.nan})
    corr_df = pd.DataFrame(corr_rows)

    assign = pd.DataFrame({"Title": T.df.Title, "Year": T.df.Year, "DOI": T.df.DOI})
    for name in FITTERS:
        assign[f"{name} topic (K={common_k})"] = results[(name, "common K")][2].argmax(1) + 1

    # ---------------------------------------------------------------- 4. export
    xlsx = OUT / "Model_Comparison.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        ranking.round(4).to_excel(xw, sheet_name="Model_Ranking")
        sel_df.to_excel(xw, sheet_name="Selected_Runs", index=False)
        topics_df.to_excel(xw, sheet_name="Topics_All_Models", index=False)
        agree_df.to_excel(xw, sheet_name="Cross_Model_Agreement", index=False)
        corr_df.to_excel(xw, sheet_name="Topic_Correspondence", index=False)
        assign.to_excel(xw, sheet_name="Paper_Assignments", index=False)
        summ.round(4).to_excel(xw, sheet_name="Grid_Summary", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 90)

    # metric bars per model (each model at its own selected K)
    own = sel_df[sel_df.Fit == "own K"].set_index("Model").loc[list(FITTERS)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, col in zip(axes, ["C_v mean over seeds", "NPMI mean over seeds", "Diversity (this run)", "Stability across seeds"]):
        bars = ax.bar(own.index, own[col], color=["#8c8c8c", "#2a78b8", "#e07b39"])
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
        ax.set_title(col.replace(" (this run)", ""), fontsize=11)
        ax.set_ylim(min(0, own[col].min() * 1.2), own[col].max() * 1.2)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Each model at its own selected K: " + ", ".join(f"{m} K={best_k[m]}" for m in FITTERS), fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT / "model_comparison_metrics.png", dpi=300)
    plt.close(fig)

    # paper-level crosstab: best model vs each other model
    others = [m for m in FITTERS if m != best_model]
    fig, axes = plt.subplots(1, 2, figsize=(6 + 1.1 * common_k, 0.55 * common_k + 2.5))
    for ax, other in zip(axes, others):
        ct = pd.crosstab(results[(best_model, "common K")][2].argmax(1) + 1, results[(other, "common K")][2].argmax(1) + 1)
        ax.imshow(ct.values, cmap="Blues")
        for (i, j), v in np.ndenumerate(ct.values):
            ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > ct.values.max() / 2 else "black")
        ax.set_xticks(range(ct.shape[1]), ct.columns); ax.set_yticks(range(ct.shape[0]), ct.index)
        ax.set_xlabel(f"{other} topic"); ax.set_ylabel(f"{best_model} topic")
        a = agree_df[((agree_df["Model A"] == best_model) & (agree_df["Model B"] == other)) |
                     ((agree_df["Model B"] == best_model) & (agree_df["Model A"] == other))].iloc[0]
        ax.set_title(f"{best_model} vs {other} (K={common_k})\nARI={a['ARI (paper assignments)']:.2f}  "
                     f"NMI={a['NMI (paper assignments)']:.2f}", fontsize=10)
    plt.tight_layout()
    fig.savefig(OUT / "model_comparison_agreement.png", dpi=300)
    plt.close(fig)

    print("\n" + topics_df.to_string(index=False))
    print("\nsaved:", xlsx)
