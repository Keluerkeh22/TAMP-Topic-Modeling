"""Supplementary analyses for the final K=5 NMF topic model (run after final_model.py).

  A. Topic x research-question alignment: which search objective (obj1/obj2/obj3 = RQ1/RQ2/RQ3) retrieved each
     paper vs. its dominant topic; chi-square test + Cramer's V on papers retrieved by exactly one objective.
  B. RQ concept coverage: number of papers mentioning each concept named in the research questions
     (regex search in title + abstract + author keywords), with the matching papers listed.
  C. Sensitivity of the topic solution to K: K=4 and K=6 fitted exactly like the final model and mapped
     onto the K=5 topics.

Studies not retrieved by any database search (added from other sources) have no search objective; they are
excluded from analysis A only and counted in its statistics table.

Usage:  python supplementary.py   -> outputs/final/Supplementary_Analyses.xlsx + PNG figures
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

import tune_models as T
from preprocess import build_raw_text, display
from topic_utils import fit_nmf_representative, fold_terms

OUT = T.OUT
RQ_TEXT = {
    "RQ1": "Which digital and emerging technologies are used to capture and monitor the data required for "
           "risk-informed transportation asset management and resilience planning?",
    "RQ2": "How are digital technologies, information systems, organisational workflows, and governance mechanisms "
           "integrated into transportation asset management practices?",
    "RQ3": "How are immersive technologies, analytical platforms, and predictive algorithms used to transform "
           "transportation asset data into forecasting, scenario planning, risk prioritisation, and predictive "
           "maintenance strategies?",
}

df = T.df
papers = pd.read_csv(OUT / "paper_topics.csv")
assert (papers.Title.values == df.Title.values).all(), "paper order mismatch with final model output"
topic_names = (papers[["Dominant topic", "Dominant topic label"]].drop_duplicates()
               .sort_values("Dominant topic").set_index("Dominant topic")["Dominant topic label"].to_dict())
tname = lambda k: f"T{k} {topic_names[k]}"

# ================================================================ A. topic x RQ alignment
objs = df["Metadata source"].fillna("").apply(lambda s: sorted({f"RQ{x}" for x in re.findall(r"obj(\d)", s)}))
no_obj = int((objs.apply(len) == 0).sum())  # studies added from outside the database searches
long = pd.DataFrame([(tname(t), rq) for t, o in zip(papers["Dominant topic"], objs) for rq in o],
                    columns=["Topic", "RQ"])
counts = pd.crosstab(long.Topic, long.RQ)
col_pct = (100 * counts / counts.sum()).round(1)
row_pct = (100 * counts.div(counts.sum(1), axis=0)).round(1)

single = objs.apply(len) == 1
ct_single = pd.crosstab(papers.loc[single, "Dominant topic"].map(tname), objs[single].str[0])
chi2, p, dof, expected = chi2_contingency(ct_single)
cramers_v = np.sqrt(chi2 / (ct_single.values.sum() * (min(ct_single.shape) - 1)))
low_expected = (expected < 5).mean()
stats = pd.DataFrame([
    ("Papers retrieved by exactly one objective (used in test)", int(single.sum())),
    ("Papers retrieved by more than one objective (excluded from test)", int((objs.apply(len) > 1).sum())),
    ("Papers not retrieved by any database search objective (excluded from analysis A)", no_obj),
    ("Chi-square", round(chi2, 2)), ("Degrees of freedom", dof), ("p-value", f"{p:.2e}"),
    ("Cramer's V (0 = none, 1 = perfect association)", round(cramers_v, 3)),
    ("Share of cells with expected count < 5", f"{100 * low_expected:.0f}%"),
], columns=["Statistic", "Value"])
print("A. alignment:\n", counts, "\n", stats.to_string(index=False))

fig, ax = plt.subplots(figsize=(8.5, 4.8))
im = ax.imshow(col_pct.values, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(len(col_pct.columns)), [f"{c}\n(n={counts[c].sum()})" for c in col_pct.columns])
ax.set_yticks(range(len(col_pct.index)), col_pct.index)
for i in range(col_pct.shape[0]):
    for j in range(col_pct.shape[1]):
        v = col_pct.values[i, j]
        ax.text(j, i, f"{v:.0f}%\n({counts.values[i, j]})", ha="center", va="center",
                color="white" if v > 50 else "black", fontsize=9)
ax.set_xlabel("Search objective that retrieved the paper")
ax.set_title(f"Topics vs research questions (% of each RQ's papers)\n"
             f"chi-square p = {p:.1e}, Cramer's V = {cramers_v:.2f}", fontsize=11)
fig.colorbar(im, ax=ax, label="% of papers retrieved for the RQ")
plt.tight_layout()
fig.savefig(OUT / "topic_rq_alignment.png", dpi=300)
plt.close(fig)

# ================================================================ B. RQ concept coverage
# (RQ, concept, case-insensitive regex, case-sensitive acronym regex or None)
CONCEPTS = [
    ("RQ1", "Structural health monitoring", r"structural health monitoring|health monitoring", r"\bSHM\b"),
    ("RQ1", "Sensors / sensor networks", r"\bsensors?\b|sensor networks?|accelerometers?|strain gauges?|fib(?:er|re)[\s-]optic", r"\bWSNs?\b"),
    ("RQ1", "Internet of Things (IoT)", r"internet[\s-]of[\s-]things", r"\bIoT\b"),
    ("RQ1", "UAV / drones", r"unmanned aerial|uncrewed aerial|unmanned aircraft|\bdrones?\b", r"\bUAVs?\b|\bUASs?\b"),
    ("RQ1", "LiDAR / laser scanning / point clouds", r"lidar|laser scann|mobile laser|point[\s-]clouds?", None),
    ("RQ1", "Satellite remote sensing / InSAR", r"remote[\s-]sensing|satellite|insar|synthetic aperture radar|sentinel[\s-]?[12]", None),
    ("RQ1", "Computer vision / cameras / photogrammetry", r"computer vision|cameras?|imagery|image[\s-]based|photogrammetr", None),
    ("RQ1", "Non-destructive testing / GPR", r"non[\s-]?destructive|ground[\s-]penetrating radar|infrared thermograph", r"\bNDT\b|\bNDE\b|\bGPR\b"),
    ("RQ1", "Vehicle-based / smartphone / crowdsourced sensing", r"smartphones?|crowd[\s-]?sourc|vehicle[\s-]based|drive[\s-]by|probe vehicles?|in[\s-]service vehicles?", None),
    ("RQ2", "Building information modeling (BIM)", r"building information model|bridge information model", r"\bBIMs?\b|\bBrIMs?\b"),
    ("RQ2", "Geographic information system (GIS)", r"geographic(?:al)? information system", r"\bGISs?\b"),
    ("RQ2", "Digital twin", r"digital[\s-]twins?", None),
    ("RQ2", "Interoperability / standards / ontologies", r"interoperab|industry foundation class|ontolog|open standards?|common data environment|data standard", r"\bIFC\b"),
    ("RQ2", "Asset management systems / inventories", r"asset management (?:systems?|plans?|programs?)|bridge management systems?|pavement management systems?|asset (?:registers?|inventor)", r"\bBMS\b|\bPMS\b|\bTAMP\b"),
    ("RQ2", "Organisational workflows / processes", r"workflows?|organi[sz]ational|business process|institutional", None),
    ("RQ2", "Governance / policy / stakeholders", r"governance|polic(?:y|ies)|stakeholders?|regulat(?:ion|ory)", None),
    ("RQ3", "Immersive technologies (VR / AR / MR / XR)", r"virtual[\s-]reality|augmented[\s-]reality|mixed[\s-]reality|extended[\s-]reality|metaverse|immersive|hololens", r"\bVR\b|\bAR\b|\bXR\b"),
    ("RQ3", "Analytical platforms / dashboards / big data", r"dashboards?|analytics? platforms?|web[\s-]based|cloud[\s-]based|big data|visuali[sz]ation platform", None),
    ("RQ3", "Predictive algorithms (AI / ML / DL)", r"machine[\s-]learning|deep[\s-]learning|artificial intelligence|neural networks?|random forest|xgboost|support vector", r"\bAI\b|\bML\b|\bLSTM\b|\bCNNs?\b"),
    ("RQ3", "Forecasting / deterioration prediction", r"forecast|predictive models?|prediction models?|deterioration (?:model|predict)", None),
    ("RQ3", "Scenario planning / scenario analysis", r"scenarios?|what[\s-]if", None),
    ("RQ3", "Risk assessment / risk-informed decisions", r"risk assessments?|risk analys[ie]s|risk management|risk[\s-]based|risk[\s-]informed", None),
    ("RQ3", "Risk prioritisation / criticality ranking", r"prioriti[sz]|criticality|ranking", None),
    ("RQ3", "Predictive maintenance / prognostics", r"predictive maintenance|condition[\s-]based maintenance|prognos", None),
    ("RQ3", "Decision support systems", r"decision[\s-]support", None),
]
raw = build_raw_text(df)
cov_rows, match_rows = [], []
for rq, concept, ci, cs in CONCEPTS:
    hit = np.array([bool(re.search(ci, t, re.I)) or bool(cs and re.search(cs, t)) for t in raw])
    row = {"RQ": rq, "Concept": concept, "Papers": int(hit.sum()), f"% of {len(df)}": round(100 * hit.mean(), 1)}
    for k in sorted(topic_names):
        row[f"in T{k}"] = int((hit & (papers["Dominant topic"].values == k)).sum())
    row["Search pattern (case-insensitive)"] = ci
    row["Acronyms (case-sensitive)"] = cs or ""
    cov_rows.append(row)
    for i in np.where(hit)[0]:
        match_rows.append({"RQ": rq, "Concept": concept, "Title": df.Title.iloc[i], "Year": df.Year.iloc[i],
                           "DOI": df.DOI.iloc[i], "Dominant topic": tname(papers["Dominant topic"].iloc[i])})
coverage = pd.DataFrame(cov_rows)
matches = pd.DataFrame(match_rows)
print("\nB. coverage:\n", coverage[["RQ", "Concept", "Papers", f"% of {len(df)}"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 9))
colors = {"RQ1": "#2a78b8", "RQ2": "#3a9e6f", "RQ3": "#e07b39"}
cov_plot = coverage.iloc[::-1]
ax.barh(cov_plot.Concept, cov_plot.Papers, color=[colors[r] for r in cov_plot.RQ])
for y, v in enumerate(cov_plot.Papers):
    ax.text(v + 1, y, str(v), va="center", fontsize=8)
ax.set_xlabel(f"Number of studies (of {len(df)}) mentioning the concept")
ax.set_title("Coverage of research-question concepts in the corpus")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], labels=list(colors),
          loc="lower right")
plt.tight_layout()
fig.savefig(OUT / "rq_concept_coverage.png", dpi=300)
plt.close(fig)

# ================================================================ C. sensitivity to K
summ = pd.read_csv(OUT / "model_grid_summary.csv")
k5 = papers["Dominant topic"].values
sens_sheets, sens_summary = {}, []
for k in (4, 6):
    fit = fit_nmf_representative(k)
    terms, _, _ = fold_terms(fit["H"], 10)
    dom = fit["dominant"] + 1
    ct = pd.crosstab(pd.Series(dom, name=f"K={k} topic"), pd.Series(k5, name="K=5 topic"))
    parent = ct.idxmax(1)  # K=5 topic contributing most papers to each K=k topic
    consistent = sum(ct.loc[t, parent[t]] for t in ct.index) / len(k5)
    topics_k = pd.DataFrame({
        f"K={k} topic": ct.index, "Papers": ct.sum(1).values,
        "Top terms": ["; ".join(display(w) for w in terms[t - 1]) for t in ct.index],
        "Main K=5 source topic": [tname(parent[t]) for t in ct.index],
        "% of its papers from that K=5 topic": [round(100 * ct.loc[t, parent[t]] / ct.loc[t].sum(), 1) for t in ct.index],
    })
    ct.columns = [tname(c) for c in ct.columns]
    sens_sheets[k] = (topics_k, ct)
    m = summ[(summ.model == "NMF") & (summ.k == k)].iloc[0]
    sens_summary.append({"K": k, "C_v": m.c_v_mean, "NPMI": m.c_npmi_mean, "Diversity": m.diversity_mean,
                         "Stability": m.stability, "Topic quality": m.topic_quality,
                         "Papers consistent with K=5 structure (%)": round(100 * consistent, 1)})
    print(f"\nC. K={k}: consistent with K=5 = {100 * consistent:.1f}%\n", topics_k.to_string(index=False))
m5 = summ[(summ.model == "NMF") & (summ.k == 5)].iloc[0]
sens_summary.insert(1, {"K": 5, "C_v": m5.c_v_mean, "NPMI": m5.c_npmi_mean, "Diversity": m5.diversity_mean,
                        "Stability": m5.stability, "Topic quality": m5.topic_quality,
                        "Papers consistent with K=5 structure (%)": 100.0})
sens_df = pd.DataFrame(sens_summary).round(4)

# ================================================================ write workbook
xlsx = OUT / "Supplementary_Analyses.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    pd.DataFrame(list(RQ_TEXT.items()), columns=["RQ", "Research question"]).to_excel(xw, sheet_name="Research_Questions", index=False)
    counts.to_excel(xw, sheet_name="RQ_Alignment_Counts")
    col_pct.to_excel(xw, sheet_name="RQ_Alignment_%_of_RQ")
    row_pct.to_excel(xw, sheet_name="RQ_Alignment_%_of_Topic")
    stats.to_excel(xw, sheet_name="RQ_Alignment_Test", index=False)
    coverage.to_excel(xw, sheet_name="RQ_Concept_Coverage", index=False)
    matches.to_excel(xw, sheet_name="RQ_Concept_Papers", index=False)
    sens_df.to_excel(xw, sheet_name="Sensitivity_Summary", index=False)
    for k, (topics_k, ct) in sens_sheets.items():
        topics_k.to_excel(xw, sheet_name=f"Sensitivity_K{k}_Topics", index=False)
        ct.to_excel(xw, sheet_name=f"Sensitivity_K{k}_vs_K5")
    for ws in xw.book.worksheets:
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 80)
print("\nsaved:", xlsx)
