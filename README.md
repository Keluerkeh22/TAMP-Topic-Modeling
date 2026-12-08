# Topic modeling for a systematic review of digital technologies in transportation asset management

This repository contains the topic-modeling code used in the systematic review
*Enhancing Transportation Asset Resilience through Emerging Digital Technologies* by Eluerkeh et al.
It identifies the main research themes in the 198 studies included in the review by comparing three topic models
(LDA, NMF and BERTopic) on the same harmonized corpus, selecting one, and reporting its topics.

## Pipeline

| Step | Script | Output (in `outputs/<TOPIC_OUT>/`) |
|---|---|---|
| Text cleaning and term harmonization | `preprocess.py` | used by all other scripts |
| 1. Model selection grid (LDA, NMF, BERTopic; K = 3 to 15; 5 seeds) | `tune_models.py` | `model_grid_runs.csv`, `model_grid_summary.csv`, `model_selection.png` |
| 1b. Side-by-side comparison of the three models | `compare_models.py` | `Model_Comparison.xlsx`, `model_comparison_*.png` |
| 2. Final model, topic tables and figures | `final_model.py` | `Topic_Model_Results.xlsx`, `topics.csv`, `paper_topics.csv`, figures |
| 3. Supplementary analyses (topic vs. research question, concept coverage, sensitivity to K) | `supplementary.py` | `Supplementary_Analyses.xlsx`, figures |

`topic_utils.py` holds the NMF fitting and term-folding steps shared by steps 2 and 3.

### Method summary

* **Text per study** is the title, abstract (publisher copyright text removed) and author keywords. Index keywords are excluded because they are database-assigned.
* **Harmonization** merges synonyms, spelling variants and acronyms into one term, for example "structural health monitoring" and "SHM", or "BIM" and "BrIM". Acronyms are expanded case-sensitively and per document: an acronym is not expanded in a study that defines it with a different meaning. Word families with the same stem are merged into their most frequent form.
* **Vocabulary** keeps terms that occur in at least 3 studies and in no more than 50% of studies.
* **Scoring** is identical for all models: C_v and NPMI coherence of the top 10 words, topic diversity, and stability across seeds (mean matched Jaccard similarity of topic word sets).
* **Selection rule**: the model with the highest mean C_v across K; then the K with the highest topic quality (NPMI x diversity, Dieng et al., 2020) for that model. The reported run is the seed that agrees best with the other seeds, not the best-scoring seed.
* **Result**: NMF (TF-IDF, Frobenius loss) with K = 5; C_v = 0.610, NPMI = 0.091, topic diversity = 0.92.

| Topic | Label | Studies |
|---|---|---|
| 1 | Bridge SHM and condition assessment | 51 |
| 2 | Network resilience to natural hazards | 50 |
| 3 | Digital twin and BIM for asset management | 41 |
| 4 | Automated pavement distress detection | 38 |
| 5 | Railway track condition monitoring | 18 |

### Notes for reuse

* NMF is initialized with `nndsvdar`, which starts from a singular value decomposition of the data. The seed only affects a small random fill, so NMF runs with different seeds are nearly identical. Its stability score therefore reflects a mostly deterministic start rather than robustness to random initialization, unlike LDA and BERTopic.
* BERTopic clusters sentence embeddings (`all-mpnet-base-v2`) of the raw title and abstract, with k-means in place of HDBSCAN so that K can be fixed. Its topic words are then taken from the harmonized tokens, so all three models are scored on the same vocabulary.
* Topic labels in `final_model.py` were written after reading each topic's top terms and representative studies. The script stops with an error if a label no longer matches its topic.

## Data

The input is a Scopus-format CSV export of the 198 included studies, with these columns:
`Authors`, `Title`, `Year`, `Source title`, `DOI`, `Abstract`, `Author Keywords`, and
`Metadata source` (which search objective retrieved each study, used only by `supplementary.py`).

The abstracts come from Scopus and Web of Science and are not redistributed here.
`data/corpus_198_dois.csv` lists the 198 studies (authors, year, title, journal, DOI and the search that retrieved each one)
so the records can be exported again from Scopus or Web of Science. Two studies were added from other sources and
not retrieved by the database searches; they are marked in the `Retrieved by` column.
The search strings and screening steps are reported in the paper (Appendix A).

## Running

Python 3.12 was used.

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"

# place the export at data/corpus_198.csv, or point TOPIC_DATA at it
python tune_models.py        # slow: 3 models x 13 values of K x 5 seeds
python compare_models.py
python final_model.py
python supplementary.py
```

`TOPIC_DATA` sets the input CSV and `TOPIC_OUT` sets the output subfolder (default `outputs/final`).
BERTopic downloads the sentence-transformer model on first use.

## Citation

If you use this code, please cite the paper (details will be added on publication).
