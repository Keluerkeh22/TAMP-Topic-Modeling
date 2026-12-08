"""Stage 2 - fit the selected model and export all results.

Selection rule (applied to outputs/final/model_grid_summary.csv from tune_models.py):
  1. model = the one with the highest mean C_v coherence across all K
  2. K     = the K with the highest topic quality (NPMI coherence x topic diversity, Dieng et al. 2020) for that model
The final run is the seed whose topics agree best with the other seeds (most representative), not the
best-scoring seed, so the reported topics are not cherry-picked.

Usage:  python final_model.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tune_models as T
from preprocess import DATA_PATH, RULES, TOKEN_MAP, display, load_corpus
from topic_utils import find_repeats, fit_nmf_representative, fold_terms, raw_top_terms

OUT = T.OUT
TOP_WORDS = 15
N_REPRESENTATIVE = 5

# Topic labels: written after reading the top words AND the representative papers of each topic
LABELS = {
    1: "Bridge SHM and condition assessment",
    2: "Network resilience to natural hazards",
    3: "Digital twin and BIM for asset management",
    4: "Automated pavement distress detection",
    5: "Railway track condition monitoring",
}
# Each label must still sit on its topic: the anchor term has to be among that topic's top 3 terms
LABEL_ANCHORS = {1: "structural_health_monitoring", 2: "resilience", 3: "digital_twin", 4: "pavement", 5: "railway"}

# ---------------------------------------------------------------- 1. selection
summ = pd.read_csv(OUT / "model_grid_summary.csv")
model_rank = summ.groupby("model").agg(mean_c_v=("c_v_mean", "mean"), mean_npmi=("c_npmi_mean", "mean"),
                                       mean_diversity=("diversity_mean", "mean"),
                                       mean_stability=("stability", "mean")).sort_values("mean_c_v", ascending=False)
best_model = model_rank.index[0]
cand = summ[summ.model == best_model]
best_k = int(cand.loc[cand.topic_quality.idxmax(), "k"])
print(model_rank.round(4).to_string(), f"\n\nselected: {best_model}, K={best_k}")
assert best_model == "NMF", "final export below is written for NMF; re-check if the selection changes"

# ---------------------------------------------------------------- 2. fit (5 seeds, keep most representative run)
fit = fit_nmf_representative(best_k)
seed, H, W, theta, dominant = fit["seed"], fit["H"], fit["W"], fit["theta"], fit["dominant"]
print("seed agreement:", {s: round(a, 3) for s, a in fit["agreement"].items()}, "-> using seed", seed)

# model-faithful top words (used for all coherence scores)
raw_terms = raw_top_terms(H, TOP_WORDS)
cv, npmi, div = T.score([t[:T.TOP_N] for t in raw_terms])
per_topic_cv = []
for t in raw_terms:
    per_topic_cv.append(T.CoherenceModel(topics=[t[:T.TOP_N]], texts=T.tokens, dictionary=T.dictionary,
                                         coherence="c_v", topn=T.TOP_N, processes=1).get_coherence())
print(f"final model: c_v={cv:.4f}  npmi={npmi:.4f}  diversity={div:.3f}")

# ---------------------------------------------------------------- 3. repetition check + fold within each topic
raw_repeats = find_repeats(raw_terms)
topic_terms, topic_weights, folds = fold_terms(H, TOP_WORDS)
print("repetitions in raw model terms:", len(raw_repeats), "| folded:", [(f["word folded"], f["into compound term"]) for f in folds])
print("repetitions in reported terms: none")
for k, anchor in LABEL_ANCHORS.items():
    assert anchor in topic_terms[k - 1][:3], f"label '{LABELS[k]}' no longer matches topic {k}: {topic_terms[k - 1][:5]}"

# ---------------------------------------------------------------- 4. tables
df = T.df
label = lambda k: LABELS.get(k + 1, f"Topic {k + 1}")
years = pd.to_numeric(df["Year"], errors="coerce")
topics_rows = []
for k in range(best_k):
    members = np.where(dominant == k)[0]
    rep = np.argsort(-theta[:, k])[:N_REPRESENTATIVE]
    topics_rows.append({
        "Topic": k + 1, "Label": label(k),
        "Top terms": "; ".join(display(t) for t in topic_terms[k]),
        "Model top terms before folding": "; ".join(display(t) for t in raw_terms[k]),
        "Papers (dominant topic)": len(members),
        "Share of corpus (%)": round(100 * len(members) / len(df), 1),
        "Mean topic proportion (%)": round(100 * theta[:, k].mean(), 1),
        "Median year": float(np.nanmedian(years.iloc[members])) if len(members) else np.nan,
        "Topic coherence C_v": round(per_topic_cv[k], 4),
        "Representative papers": " || ".join(f"{df.Title.iloc[i]} ({df.Year.iloc[i]})" for i in rep),
    })
topics_df = pd.DataFrame(topics_rows)

paper_df = pd.DataFrame({
    "Title": df.Title, "Year": df.Year, "Authors": df.Authors, "Source title": df["Source title"], "DOI": df.DOI,
    "Dominant topic": dominant + 1, "Dominant topic label": [label(k) for k in dominant],
    "Dominant topic proportion": theta.max(1).round(4),
    "Secondary topic": np.argsort(-theta, 1)[:, 1] + 1,
    "Secondary topic proportion": np.sort(theta, 1)[:, -2].round(4),
    "Mixed-topic paper (dominant < 0.40)": np.where(theta.max(1) < 0.40, "yes", "no"),
})
for k in range(best_k):
    paper_df[f"T{k + 1} proportion"] = theta[:, k].round(4)

terms_long = pd.DataFrame([{"Topic": k + 1, "Label": label(k), "Rank": r + 1, "Term": display(t), "Weight": round(w, 5)}
                           for k in range(best_k) for r, (t, w) in enumerate(zip(topic_terms[k], topic_weights[k]))])

trend = (pd.crosstab(years, dominant + 1).reindex(columns=range(1, best_k + 1), fill_value=0))
trend.columns = [f"T{c} {label(c - 1)}" for c in trend.columns]
trend.index.name = "Year"

# ---------------------------------------------------------------- 5. harmonization audit tables
_, _, _, repl_log, conflicts, family_map, stem_dropped = load_corpus()
# one row per canonical term (a term can have several rules, e.g. condition_assessment)
_rules = {}
for c, lf, ac in RULES:
    r = _rules.setdefault(c, {"lf": [], "ac": []})
    if lf: r["lf"].append(lf)
    if ac: r["ac"].append(ac)
rules_df = pd.DataFrame([{"Harmonized term": display(c), "Canonical token": c,
                          "Long-form variants merged (regex)": "|".join(r["lf"]),
                          "Acronyms merged (case-sensitive)": "|".join(r["ac"]),
                          "Replacements made in corpus": repl_log.get(c, 0)} for c, r in _rules.items()])
token_df = pd.DataFrame([{"Variant": a, "Merged into": b} for a, b in TOKEN_MAP.items()])
fam_df = (pd.DataFrame([{"Word form": w, "Merged into": h} for w, h in family_map.items() if w != h])
          .sort_values(["Merged into", "Word form"]))
conf_df = pd.DataFrame(conflicts, columns=["Paper row", "Rule not applied", "Reason (paper's own definition)"])
conf_df["Paper title"] = [df.Title.iloc[i] for i in conf_df["Paper row"]]

settings = pd.DataFrame([
    ("Input file", os.path.basename(DATA_PATH)),
    ("Papers", len(df)),
    ("Text used", "Title + Abstract (publisher copyright text removed) + Author Keywords"),
    ("Vocabulary filter", f"term in >= {T.NO_BELOW} papers and <= {int(T.NO_ABOVE * 100)}% of papers"),
    ("Vocabulary size", len(T.vocab)),
    ("Models compared", "LDA (gensim), NMF (scikit-learn, TF-IDF), BERTopic (all-mpnet-base-v2 + UMAP + k-means)"),
    ("K range / seeds", f"{min(T.K_RANGE)}-{max(T.K_RANGE)} topics x {len(T.SEEDS)} seeds {T.SEEDS}"),
    ("Metrics", "C_v and NPMI coherence (top-10 words), topic diversity, seed stability (matched Jaccard)"),
    ("Selected model", best_model), ("Selected K", best_k), ("Final run seed", seed),
    ("Final C_v", round(cv, 4)), ("Final NPMI", round(npmi, 4)), ("Final topic diversity", round(div, 4)),
    ("NMF settings", "TF-IDF (sublinear tf), init=nndsvdar, Frobenius loss, max_iter=2000"),
], columns=["Setting", "Value"])

xlsx = OUT / "Topic_Model_Results.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    topics_df.to_excel(xw, sheet_name="Topics", index=False)
    terms_long.to_excel(xw, sheet_name="Topic_Terms", index=False)
    paper_df.to_excel(xw, sheet_name="Paper_Topics", index=False)
    trend.to_excel(xw, sheet_name="Topics_by_Year")
    summ.round(4).to_excel(xw, sheet_name="Model_Selection_Grid", index=False)
    model_rank.round(4).to_excel(xw, sheet_name="Model_Ranking")
    rules_df.to_excel(xw, sheet_name="Harmonization_Rules", index=False)
    token_df.to_excel(xw, sheet_name="Harmonization_Tokens", index=False)
    fam_df.to_excel(xw, sheet_name="Word_Family_Merges", index=False)
    conf_df.to_excel(xw, sheet_name="Acronym_Conflicts", index=False)
    pd.DataFrame([dict(r, status="resolved by folding into compound term") for r in raw_repeats]
                 or [{"topic": "-", "term_a": "none found"}]).to_excel(xw, sheet_name="Repetition_Check", index=False)
    pd.DataFrame(folds or [{"topic": "-", "word folded": "none"}]).to_excel(xw, sheet_name="Term_Folding", index=False)
    settings.to_excel(xw, sheet_name="Settings", index=False)
    for ws in xw.book.worksheets:
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 80)
topics_df.to_csv(OUT / "topics.csv", index=False)
paper_df.to_csv(OUT / "paper_topics.csv", index=False)

# ---------------------------------------------------------------- 6. figures
COLORS = ["#2a78b8", "#e07b39", "#3a9e6f", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c",
          "#ccb974", "#64b5cd", "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b2"]
cols = min(best_k, 3)
rows_ = int(np.ceil(best_k / cols))
fig, axes = plt.subplots(rows_, cols, figsize=(6.5 * cols, 5.2 * rows_))
axes = np.atleast_1d(axes).ravel()
for k in range(best_k):
    ax = axes[k]
    ax.barh([display(t) for t in topic_terms[k][:10]][::-1], topic_weights[k][:10][::-1], color=COLORS[k])
    ax.set_title(f"T{k + 1}. {label(k)}\n({(dominant == k).sum()} papers)", fontsize=11, fontweight="bold")
    ax.set_xlabel("NMF term weight")
    ax.tick_params(axis="y", labelsize=9)
for ax in axes[best_k:]:
    ax.axis("off")
plt.tight_layout()
fig.savefig(OUT / "topic_top_terms.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
bottom = np.zeros(len(trend))
for k, c in enumerate(trend.columns):
    ax.bar(trend.index.astype(int), trend[c], bottom=bottom, color=COLORS[k], label=c)
    bottom += trend[c].values
ax.set_xlabel("Publication year"); ax.set_ylabel("Papers (by dominant topic)")
ax.set_xticks(trend.index.astype(int))
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Topic prevalence over time")
plt.tight_layout()
fig.savefig(OUT / "topic_trend_by_year.png", dpi=300)
plt.close(fig)

print("\n" + topics_df[["Topic", "Label", "Papers (dominant topic)", "Share of corpus (%)", "Topic coherence C_v"]]
      .to_string(index=False))
for k in range(best_k):
    print(f"\nT{k + 1} terms: {'; '.join(display(t) for t in topic_terms[k])}")
    for i in np.argsort(-theta[:, k])[:N_REPRESENTATIVE]:
        print(f"    {theta[i, k]:.2f}  {df.Title.iloc[i][:120]}")
print("\nsaved:", xlsx)
