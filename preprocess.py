"""Cleaning + terminology harmonization for the 198-study transportation asset management corpus.

Document text = Title + Abstract (publisher boilerplate removed) + Author Keywords.
Index Keywords are excluded: they are database-assigned (e.g. "human", "female", "controlled study")
and add noise that is not the authors' own terminology.

Harmonization merges synonyms, acronyms and spelling variants into ONE canonical term, e.g.
    "structural health monitoring", "SHM"            -> structural_health_monitoring
    "building information modelling", "BIM", "BrIM" -> building_information_modeling
Acronym rules are applied case-sensitively and per document: if a paper defines an acronym with a
different meaning (e.g. "Decision Trees (DT)"), that acronym is NOT expanded in that paper.
"""
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Input: Scopus-format CSV of the 198 included studies (not distributed; see README). TOPIC_DATA overrides it.
DATA_PATH = os.environ.get("TOPIC_DATA", str(Path(__file__).parent / "data" / "corpus_198.csv"))

# Publisher boilerplate always sits at the end of the abstract: "© 2025 Elsevier...", "(C) 2017 ...", "& COPY; 2023 ..."
BOILERPLATE = re.compile(r"(?:Copyright\s*)?(?:©|\(C\)\s*(?:\d{4}|Copyright)|&\s*COPY;).*$", re.S)

# (canonical, long-form regex [case-insensitive] or None, acronym regex [case-sensitive] or None)
# Order matters: more specific rules come before the rules they overlap with.
RULES = [
    ("building_information_modeling", r"(?:building|bridge) information model(?:l?ing|s)?", r"BIMs?|BrIMs?"),
    ("condition_assessment", r"(?:structural |bridge )?health (?:assessments?|evaluations?)", None),
    ("structural_health_monitoring",
     r"(?:(?:structural|bridge|road|tunnel|infrastructure) )?health monitoring|(?:bridge )?structural monitoring|bridge monitoring",
     r"SHM"),
    ("condition_monitoring", r"condition monitoring", None),
    ("condition_rating", r"condition ratings?", None),
    ("boundary_condition", r"boundary conditions?", None),
    ("digital_twin", r"digital[\s-]twins?", r"DTs?"),
    ("geographic_information_system", r"geographic(?:al)? information systems?", r"GISs?"),
    ("artificial_intelligence", r"artificial intelligence", r"AI"),
    ("machine_learning", r"machine[\s-]learning", r"ML"),
    ("deep_learning", r"deep[\s-]learning", r"DL"),
    ("unmanned_aerial_vehicle",
     r"(?:unmanned|uncrewed|autonomous) aerial (?:vehicles?|systems?)|unmanned aircraft(?: systems?)?|drones?",
     r"UAVs?|UASs?"),
    ("convolutional_neural_network", r"convolution(?:al)? neural networks?", r"CNNs?"),
    ("graph_neural_network", r"graph neural networks?", r"GNNs?"),
    ("generative_adversarial_network", r"generative adversarial networks?", r"GANs?"),
    ("neural_network", r"artificial neural networks?|neural networks?", r"ANNs?"),
    ("long_short_term_memory", r"long short[\s-]term memory", r"LSTM"),
    ("random_forest", r"random forests?", r"RF"),
    ("support_vector_machine", r"support vector machines?", r"SVMs?"),
    ("large_language_model", r"large language models?", r"LLMs?"),
    ("natural_language_processing", r"natural language processing", r"NLP"),
    ("optical_character_recognition", r"optical character recognition", r"OCR"),
    ("internet_of_things", r"internet[\s-]of[\s-]things", r"IoT"),
    ("lidar_laser_scanning", r"light detection and ranging|laser scann(?:ing|ers?)|mobile laser systems?|lidar", r"MLS|TLS"),
    ("insar", r"interferometric synthetic aperture radar|insar", None),
    ("ground_penetrating_radar", r"ground[\s-]penetrating radar", r"GPR"),
    ("non_destructive_testing",
     r"non[\s-]?destructive (?:testing|tests?|evaluations?|techniques?|methods?|inspections?)", r"NDTs?|NDE"),
    ("industry_foundation_classes", r"industry foundation class(?:es)?", r"IFC"),
    ("operation_and_maintenance", r"operations? (?:and|&) maintenance", r"O&M"),
    ("international_roughness_index", r"international roughness index", r"IRI"),
    ("pavement_condition_index", r"pavement condition index", r"PCI"),
    ("intelligent_transportation_system", r"intelligent transport(?:ation)? systems?", r"ITS"),
    ("finite_element", r"finite[\s-]element(?: methods?| models?| modell?ing| analys[ie]s)?", r"FEM|FEA|FE"),
    ("reinforced_concrete", r"reinforced[\s-]concrete", r"RC"),
    ("bridge_management_system", r"bridge management systems?", r"BMS"),
    ("department_of_transportation", r"departments? of transportation", r"DOTs?"),
    ("shap", r"shapley additive explanations?", r"SHAP"),
    ("gnss_gps", r"global navigation satellite systems?|global positioning systems?", r"GNSS|GPS"),
    ("information_technology", r"information technolog(?:y|ies)", r"IT"),
    ("asset_management",
     r"(?:transportation |transport )?asset management(?: plans?| programs?)?", r"TAMP|TAM"),
    # established multi-word terms (no acronym) kept as single tokens so they are not split apart
    ("data_fusion",
     r"(?:multi[\s-]?(?:source|modal|sensor) )?(?:data|sensor|information) fusion|multi[\s-]?(?:modal|sensor|source) fusion",
     None),
    ("digital_elevation_model", r"digital elevation models?", r"DEMs?"),
    ("photogrammetry", r"(?:digital |close[\s-]range )?photogrammetry", None),
    ("computer_vision", r"computer vision", None),
    ("remote_sensing", r"remote[\s-]sensing", None),
    ("point_cloud", r"point[\s-]clouds?", None),
    ("decision_making", r"decision[\s-]making", None),
    ("decision_support", r"decision[\s-]support(?: systems?| tools?)?", None),
    ("life_cycle", r"life[\s-]?cycles?", None),
    ("real_time", r"real[\s-]time", None),
    ("big_data", r"big data", None),
    ("climate_change", r"climate change", None),
    ("natural_hazard", r"natural hazards?", None),
    ("condition_assessment", r"condition assessments?", None),
    ("risk_assessment", r"risk assessments?", None),
    ("risk_management", r"risk management", None),
    ("predictive_maintenance", r"predictive maintenance", None),
    ("early_warning", r"early[\s-]warning", None),
    ("object_detection", r"object detection", None),
    ("semantic_segmentation", r"semantic segmentation", None),
    ("transfer_learning", r"transfer learning", None),
    ("uncertainty_quantification", r"uncertainty quantification", None),
    ("visual_inspection", r"visual inspections?", None),
    ("state_of_good_repair", r"state of good repair", None),
    ("data_driven", r"data[\s-]driven", None),
    ("long_term", r"long[\s-]term", None),
    ("short_term", r"short[\s-]term", None),
    ("real_world", r"real[\s-]world", None),
    ("long_span", r"long[\s-]span", None),
]

# single-token variants (applied after lemmatization)
TOKEN_MAP = {
    "rail": "railway", "railroad": "railway", "railways": "railway",
    "transport": "transportation", "roadway": "road",
    "health": "condition",  # remaining uses: "health status / state / condition" (health monitoring -> SHM above)
    "digital": "digitalization", "digitalized": "digitalization", "digitization": "digitalization",
    "resilient": "resilience", "resiliency": "resilience",
    "modelling": "modeling", "modelled": "modeled",
    "optimisation": "optimization", "optimise": "optimize", "optimised": "optimized",
    "utilisation": "utilization", "visualisation": "visualization", "characterisation": "characterization",
    "prioritisation": "prioritization", "organisation": "organization", "standardisation": "standardization",
    "behaviour": "behavior", "centre": "center", "analyse": "analyze", "analysed": "analyzed",
    "defence": "defense", "labour": "labor",
}

ACADEMIC_STOP = {
    # generic research-writing words that carry no topical meaning
    "paper", "study", "studies", "research", "article", "review", "work", "author", "authors",
    "propose", "proposed", "proposes", "present", "presents", "presented", "introduce", "introduces",
    "method", "methods", "methodology", "approach", "approaches", "framework", "technique", "techniques",
    "result", "results", "finding", "findings", "conclusion", "demonstrate", "demonstrates", "demonstrated",
    "show", "shows", "shown", "showed", "indicate", "indicates", "indicated", "reveal", "revealed",
    "based", "using", "use", "used", "uses", "utilize", "utilized", "utilizing", "apply", "applied",
    "new", "novel", "various", "different", "several", "multiple", "specific", "overall", "potential",
    "significant", "significantly", "high", "higher", "low", "lower", "effective", "effectively",
    "provide", "provides", "provided", "providing", "enable", "enables", "enabling", "allow", "allows",
    "also", "however", "thus", "therefore", "furthermore", "moreover", "within", "well", "can", "may",
    "including", "include", "includes", "key", "main", "major", "current", "existing", "recent",
    "develop", "developed", "developing", "development", "aim", "aims", "aimed", "objective",
    "address", "addresses", "addressing", "improve", "improved", "improving", "improvement",
    "enhance", "enhanced", "enhancing", "achieve", "achieved", "achieves", "support", "supports",
    "compared", "comparison", "respectively", "per", "via", "et", "al", "eg", "ie", "etc",
    "one", "two", "three", "four", "five", "first", "second", "third", "fourth", "finally",
    "model", "models", "modeling", "modeled", "system", "systems", "technology", "technologies",
    "application", "applications", "case", "field", "area", "areas", "level", "levels", "type", "types",
    "process", "processes", "performance", "accuracy", "accurate", "effectiveness", "efficient",
    "efficiency", "challenge", "challenges", "issue", "issues", "need", "needs", "important",
    "critical", "large", "small", "scale", "time", "way", "ways", "number", "total", "set",
    "make", "making", "made", "help", "helps", "better", "best", "good", "great", "like", "useful",
    "increase", "increased", "increasing", "reduce", "reduced", "reducing", "reduction",
    "integration", "integrated", "integrating", "integrate", "integrates", "role", "future",
    "practical", "practice", "practices", "insight", "insights", "able", "ability", "strategy",
    "strategies", "solution", "solutions", "comprehensive", "robust", "reliable", "advanced",
    "advance", "advances", "advancement", "advancements", "emerging", "state", "art", "traditional",
    "conventional", "typically", "particularly", "especially", "respect", "related", "relevant",
    "significance", "limited", "lack", "limitation", "limitations", "gap", "gaps", "value", "values",
    "evaluate", "evaluated", "evaluation", "analysis", "analyses", "analyze", "analyzed", "tool",
    "tools", "task", "tasks", "stage", "stages", "component", "components", "factor", "factors",
    "offer", "offers", "offered", "essential", "identify", "identified", "identifying", "mean", "driven",
    "real", "multi", "term", "source", "sources",  # leftover fragments of hyphenated compounds
    "ensuring", "addition", "established", "pose", "incorporating", "leveraging", "obtained", "highlight",
    "contribution", "conducted", "considering", "determine", "remains", "facilitate", "explores",
    "investigates", "lead", "employed", "caused", "subsequently", "according", "affect", "confirming",
    "created", "illustrate", "examine", "possible", "involving", "following", "understand", "outperforming",
    "serve", "suggest", "concludes", "comprising", "underscore", "notably", "occur", "emphasizing",
    "regarding", "produce", "overcome", "successful", "widely", "ultimately", "relative", "frequent",
    "entire", "appropriate", "carried", "described", "yield", "gain", "play", "purpose", "unique", "concern",
    "face", "combined", "derived", "exhibit", "available", "extend", "corresponding", "defined", "assist",
    "guide", "vital", "initial", "original", "near", "requirement", "focusing", "representative",
    "crucial", "capability", "generation",
    "information", "data", "network", "networks",  # data/network: generic here; compounds (data_fusion, neural_network, ...) kept
}
STOPWORDS = set(ENGLISH_STOP_WORDS) | ACADEMIC_STOP

_lemmatizer = WordNetLemmatizer()
_compiled = []
for canon, long_re, acr_re in RULES:
    _compiled.append((
        canon,
        re.compile(rf"\b(?:{long_re})\b", re.I) if long_re else None,
        # "long form (ACR)" -> one canonical token, so the definition is not double counted
        re.compile(rf"\b(?:{long_re})\s*\(\s*(?:{acr_re})\s*\)", re.I) if long_re and acr_re else None,
        re.compile(rf"(?<![A-Za-z0-9&])(?:{acr_re})(?![A-Za-z0-9&])") if acr_re else None,
        re.compile(rf"\((?:{acr_re})\)") if acr_re else None,
        re.compile(rf"(?:{long_re})[\s\-]*\((?:{acr_re})\)", re.I) if long_re and acr_re else None,
    ))


def build_raw_text(df: pd.DataFrame) -> list[str]:
    docs = []
    for _, r in df.iterrows():
        title = str(r["Title"]) if pd.notna(r["Title"]) else ""
        if title.isupper():  # ALL-CAPS titles would otherwise trigger case-sensitive acronym rules
            title = title.capitalize()
        abstract = BOILERPLATE.sub("", str(r["Abstract"]) if pd.notna(r["Abstract"]) else "").strip()
        kws = str(r["Author Keywords"]) if pd.notna(r["Author Keywords"]) else ""
        docs.append(f"{title}. {abstract} {kws.replace(';', '.')}")
    return docs


# "condition(s)" meaning circumstances (not asset condition): keep the modifier, drop the word
CIRCUMSTANCE = re.compile(r"\b(environmental|operational|operating|service|weather|extreme|low-light|lighting|loading|field|traffic|climatic|geological)\s+conditions?\b", re.I)


def harmonize(text: str, log: Counter, conflicts: list, doc_id: int) -> str:
    text = CIRCUMSTANCE.sub(lambda m: m.group(1), text)
    for canon, long_p, def_p, acr_p, any_def_p, good_def_p in _compiled:
        # per-document conflict check: acronym defined in this paper with a DIFFERENT long form
        acr_ok = acr_p is not None
        if acr_p is not None and any_def_p.search(text):
            if good_def_p is None or not good_def_p.search(text):
                acr_ok = False
                m = any_def_p.search(text)
                conflicts.append((doc_id, canon, text[max(0, m.start() - 60):m.end()]))
        if def_p is not None:
            text, n = def_p.subn(f" {canon} ", text); log[canon] += n
        if long_p is not None:
            text, n = long_p.subn(f" {canon} ", text); log[canon] += n
        if acr_ok:
            text, n = acr_p.subn(f" {canon} ", text); log[canon] += n
    return text


PREFIX_HYPHEN = re.compile(r"\b(multi|semi|non|self|pre|post|sub|cross|inter|intra)-(?=[a-z])")


def tokenize(text: str) -> list[str]:
    out = []
    text = PREFIX_HYPHEN.sub(lambda m: m.group(1), text.lower())  # multi-source -> multisource, semi-automated -> semiautomated
    for tok in re.findall(r"[a-z][a-z0-9_]*", text):
        if "_" not in tok:
            tok = _lemmatizer.lemmatize(tok)
            tok = TOKEN_MAP.get(tok, tok)
        if len(tok) > 2 and tok not in STOPWORDS:
            out.append(tok)
    return out


# Word families (same Porter stem) are merged into their most frequent form so topic word lists are not
# repetitive (prediction / predictive / predict -> prediction). These words share a stem with a word of a
# DIFFERENT meaning, so they are never merged into a family.
NO_MERGE = {
    "visual", "serviceability", "tracking", "training", "trained", "segmentation", "segmented", "mobility",
    "emerged", "experience", "community", "rating", "local", "localized", "computer", "computing", "positive",
    "natural", "nature", "engine", "generalization", "general", "generally", "transformer", "transformative",
    "conditional", "numerous", "consists", "consisting", "subjected", "accounting", "elevated", "intensive",
    "intense", "indicating", "ranging", "coordinate", "embedding", "augmented", "unit", "united", "transition",
    "spanning", "lighting", "modality", "programming", "structured", "sense", "integrity", "closed",
    "responsibility", "responsible", "generalize", "generalized", "generalizes", "diversion", "conduction",
    "conductivity", "mechanical", "mechanic", "reflectivity", "regularization", "formation", "federal",
    "embeddings", "logistics", "lining", "building",
}
# meaningful words that only share a stem with a stopword (e.g. severity ~ several) -> never dropped
STOP_KEEP = {"reliability", "severity", "severe", "emergency", "criticality", "authority", "indicator",
             "utility", "specification"}
_stemmer = PorterStemmer()
STOP_STEMS = {_stemmer.stem(w) for w in ACADEMIC_STOP}


def normalize_families(tokens: list[list[str]]):
    """Drop inflections of stopwords, then map each word family to its most frequent member."""
    stem = {}
    for doc in tokens:
        for t in doc:
            if t not in stem:
                stem[t] = t if "_" in t else _stemmer.stem(t)
    dropped = {t for t, s in stem.items()
               if "_" not in t and t not in NO_MERGE and t not in STOP_KEEP and s in STOP_STEMS}
    tokens = [[t for t in doc if t not in dropped] for doc in tokens]
    freq = Counter(t for doc in tokens for t in doc)
    families = defaultdict(list)
    for t in freq:
        families[("word", t) if (t in NO_MERGE or "_" in t) else ("stem", stem[t])].append(t)
    family_map = {}
    for members in families.values():
        head = max(members, key=lambda w: (freq[w], -len(w)))
        for m in members:
            family_map[m] = head
    tokens = [[family_map[t] for t in doc] for doc in tokens]
    return tokens, family_map, sorted(dropped)


def load_corpus(path: str = DATA_PATH):
    """Returns (dataframe, raw_docs, token_lists, replacement_log, conflicts, family_map, stem_dropped)."""
    df = pd.read_csv(path)
    raw = build_raw_text(df)
    log, conflicts = Counter(), []
    harmonized = [harmonize(t, log, conflicts, i) for i, t in enumerate(raw)]
    tokens = [tokenize(t) for t in harmonized]
    tokens, family_map, dropped = normalize_families(tokens)
    return df, raw, tokens, log, conflicts, family_map, dropped


if __name__ == "__main__":
    df, raw, tokens, log, conflicts, family_map, dropped = load_corpus()
    print("docs:", len(tokens), "| mean tokens/doc:", round(sum(map(len, tokens)) / len(tokens), 1))
    print("\nper-document acronym conflicts (acronym NOT expanded in that paper):")
    for c in conflicts:
        print("  ", c)
    print("\nreplacements per canonical term:")
    for k, v in sorted(log.items(), key=lambda x: -x[1]):
        print(f"   {v:4d}  {k}")
    df_count = Counter(t for doc in tokens for t in set(doc))
    print("\ntop 80 terms by document frequency:")
    print(", ".join(f"{t}({n})" for t, n in df_count.most_common(80)))


# Human-readable labels for harmonized terms (acronym shown once, in brackets)
DISPLAY = {
    "building_information_modeling": "building information modeling (BIM)",
    "structural_health_monitoring": "structural health monitoring (SHM)",
    "digital_twin": "digital twin (DT)",
    "geographic_information_system": "geographic information system (GIS)",
    "artificial_intelligence": "artificial intelligence (AI)",
    "machine_learning": "machine learning (ML)",
    "deep_learning": "deep learning (DL)",
    "unmanned_aerial_vehicle": "unmanned aerial vehicle (UAV/drone)",
    "convolutional_neural_network": "convolutional neural network (CNN)",
    "graph_neural_network": "graph neural network (GNN)",
    "generative_adversarial_network": "generative adversarial network (GAN)",
    "neural_network": "neural network (ANN)",
    "long_short_term_memory": "long short-term memory (LSTM)",
    "random_forest": "random forest (RF)",
    "support_vector_machine": "support vector machine (SVM)",
    "large_language_model": "large language model (LLM)",
    "natural_language_processing": "natural language processing (NLP)",
    "optical_character_recognition": "optical character recognition (OCR)",
    "internet_of_things": "internet of things (IoT)",
    "lidar_laser_scanning": "LiDAR / laser scanning",
    "insar": "InSAR",
    "ground_penetrating_radar": "ground-penetrating radar (GPR)",
    "non_destructive_testing": "non-destructive testing (NDT/NDE)",
    "industry_foundation_classes": "industry foundation classes (IFC)",
    "operation_and_maintenance": "operation and maintenance (O&M)",
    "international_roughness_index": "international roughness index (IRI)",
    "pavement_condition_index": "pavement condition index (PCI)",
    "intelligent_transportation_system": "intelligent transportation system (ITS)",
    "finite_element": "finite element (FE/FEM)",
    "reinforced_concrete": "reinforced concrete (RC)",
    "bridge_management_system": "bridge management system (BMS)",
    "department_of_transportation": "department of transportation (DOT)",
    "shap": "SHAP",
    "gnss_gps": "GNSS/GPS",
    "information_technology": "information technology (IT)",
    "bayesian": "Bayesian",
}


def display(term: str) -> str:
    return DISPLAY.get(term, term.replace("_", " "))
