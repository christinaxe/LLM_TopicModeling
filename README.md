# Reputational Risk Topic Modelling in SEC 10-K Filings

### ▶ [**Explore the interactive dashboard →**](https://llm-topic-modeling.streamlit.app)

Dynamic topic modelling of **reputational risk** disclosures in SEC EDGAR 10-K annual reports
(Item 1A: Risk Factors), using BERTopic across 110 S&P 500 companies and 16 years of filings.

| | |
|---|---|
| **Corpus** | 110 companies · 11 GICS sectors · 2010–2025 · 1,661 filings |
| **Text analysed** | 14,939 risk-factor chunks (filtered from 76,581) |
| **Keyword dictionary** | 14 categories · 358 phrases, derived from 5 academic papers |
| **Topics discovered** | 29, via BERTopic (tuned over 36 configurations) |
| **Evaluation** | 150 hand-labelled chunks · mean BERTScore F1 **0.792** |

---

## What this project does

Companies are required to disclose their material risks in Item 1A of their annual report. Those
disclosures are a consistent, comparable record of what firms themselves consider threatening —
and how that changes over time.

This project reads 16 years of those disclosures and asks which **reputational** risk themes emerge,
grow, or fade. It combines two complementary approaches:

- **A rule-based keyword dictionary** — 14 reputational risk categories built from the academic
  literature, used both to explore the corpus and to filter which text the model sees.
- **Unsupervised topic modelling** — BERTopic discovers themes directly from the language of the
  filtered disclosures, without being told the categories in advance.

The two are then compared against a manually labelled gold standard to measure how well the
model's discovered topics align with human judgement.

## Results

- **29 topics** emerged from the filtered corpus, spanning themes such as cybersecurity and data
  privacy, product and health regulation, environmental and energy regulation, and governance
  and anti-bribery compliance.
- **Mean BERTScore F1 of 0.792** between the model's topic keywords and the keyword vocabulary of
  the category a human assigned to the same text.
- Topic frequencies are tracked per year, so individual themes can be followed across the full
  2010–2025 period in the dashboard.

Topics are represented by their highest-weighted c-TF-IDF keywords rather than hand-written names,
so each topic's label reflects the vocabulary the model actually learned.

## Method highlights

- **Complete filing histories.** SEC's submissions feed returns only a company's ~1,000 most recent
  filings — for active filers such as banks, that silently truncates history before 2010. The
  extractor pages through EDGAR's archived filing index to recover full histories.
- **Robust Item 1A extraction.** 10-Ks have no fixed layout, and "Item 1A" also appears in tables of
  contents and cross-references. The extractor builds every candidate section, keeps the longest one
  bounded by a following section header, and rejects anything under 1,000 characters —
  **94.4%** extraction success across 1,760 filings.
- **Chunking justified empirically.** Sections are split into paragraph-sized chunks (≈ one risk
  each); the 400-word cap was chosen from a sensitivity analysis over 38,142 paragraphs
  ([`step2_chunk_size_analysis.md`](data/processed/step2_chunk_size_analysis.md)).
- **Literature-grounded dictionary.** 52 raw categories from five papers were consolidated into 14,
  then extended with filing-specific phrasing via an LLM-assisted pass
  ([`dictionary-documentation.md`](dictionary-documentation.md)).
- **Hyperparameter search with a coherence metric.** 36 UMAP/HDBSCAN configurations were compared
  using a from-scratch NPMI topic-coherence implementation, constrained to solutions with ≤50%
  unassigned text and 10–80 topics. Winner: `n_neighbors=25`, `min_cluster_size=70`,
  `min_samples=default`.
- **Cross-taxonomy evaluation.** Because 29 emergent topics and 14 predefined categories have no
  one-to-one mapping, BERTScore compares the *meaning* of each topic's keywords against the
  keyword list of its human-assigned category, rather than requiring exact label matches.

## Pipeline: 5 steps

Every file is prefixed with the step that produces (or belongs to) it.

| Step | Name | Run | Produces |
|---|---|---|---|
| 1 | Data extraction | `notebooks/step1_explore_companies.ipynb`, then `notebooks/step1_extraction_pipeline.ipynb` (both use `src/step1_edgar.py`) | `data/step1_availability.csv`, `data/step1_selected_companies.csv`, `data/item1a/`, `data/step1_filing_index.csv`, `data/step1_corpus.csv` |
| 2 | Preprocessing | `python -m src.step2_preprocess`, then `python -m src.step2_keyword_filter` | `data/processed/step2_chunks_clean.csv`, `data/processed/step2_filtered_corpus.csv` |
| 3 | Model | `python src/step3_model.py` (first run caches embeddings) → `python src/step3_tune_hyperparameters.py` → `python src/step3_model.py` again (picks up tuned params) → `python src/step3_visualize.py` | `data/processed/step3_embeddings.npy`, `outputs/models/`, `data/processed/step3_corpus_with_bert_topics.csv`, `outputs/step3_best_params.json`, `outputs/step3_topics_over_time.csv`, `outputs/visualizations/` |
| 4 | Evaluation | `python src/step4_evaluate.py` (reads the hand-labeled `data/step4_corpus_sample_150_manual.csv`, drawn by `src/make_corpus_sample.py`) | `outputs/step4_evaluation_results.csv`, `outputs/step4_evaluation_set.csv` |
| 5 | Dashboard | `streamlit run app/app.py` | interactive dashboard reading the outputs of steps 3–4 |

**Stack:** Python · pandas · sentence-transformers (`all-mpnet-base-v2`) · UMAP · HDBSCAN ·
BERTopic · bert-score · Streamlit · Plotly

## Setup

```bash
python3 -m venv ~/.venvs/repurisk-env
source ~/.venvs/repurisk-env/bin/activate
pip install -r requirements.txt      # full pipeline
jupyter notebook
```

To run only the dashboard (it reads precomputed outputs and needs no modelling dependencies):

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

## Project structure

```
topic-modeling-G5/
├── notebooks/
│   ├── step1_explore_companies.ipynb    # Select a sector-balanced S&P 500 sample
│   └── step1_extraction_pipeline.ipynb  # Fetch 10-Ks, extract Item 1A, build corpus
├── src/
│   ├── step1_edgar.py                   # EDGAR client: listing, download, Item 1A extraction
│   ├── step2_preprocess.py              # Cleaning + chunking (step1_corpus.csv -> chunks)
│   ├── step2_keyword_filter.py          # Keep only chunks matching the keyword dictionary
│   ├── step2_analyze_chunk_size.py      # QA: justifies the chunking thresholds
│   ├── step3_model.py                   # BERTopic training (uses tuned params if present)
│   ├── step3_tune_hyperparameters.py    # Grid search (NPMI coherence) -> step3_best_params.json
│   ├── step3_visualize.py               # Distance map, topic barcharts, topics over time
│   ├── step4_evaluate.py                # Evaluation incl. BERTScore
│   ├── make_corpus_sample.py            # Utility: draw the 150-chunk evaluation sample
│   ├── make_keyword_csv.py              # Utility: export keyword_categories.json -> CSV
│   └── make_keyword_excel.py            # Utility: same export as Excel
├── app/
│   ├── app.py                           # Step 5: Streamlit dashboard
│   └── requirements.txt                 # Dashboard-only dependencies (for deployment)
├── data/
│   ├── item1a/                          # Extracted Item 1A text, one file per company-year
│   ├── step1_availability.csv           # Cached 10-K coverage matrix
│   ├── step1_selected_companies.csv     # Final company selection
│   ├── step1_filing_index.csv           # Per-filing extraction status
│   ├── step1_corpus.csv                 # Document corpus, one row per filing
│   ├── step2_keyword_dictionary.csv     # CSV export of the keyword dictionary
│   ├── step4_corpus_sample_150_manual.csv  # Hand-labeled evaluation sample
│   └── processed/
│       ├── step2_chunks_clean.csv       # Model-ready chunks
│       ├── step2_filtered_corpus.csv    # Chunks matching >=1 keyword category (training corpus)
│       ├── step2_chunk_size_analysis.md # Why chunks are 20-400 words (+ .png chart)
│       ├── step3_embeddings.npy         # Cached sentence-transformer embeddings
│       ├── step3_corpus_with_bert_topics.csv  # Chunks + assigned BERTopic topic
│       └── step4_corpus_sample_150.csv  # Raw (unlabeled) evaluation sample
├── outputs/
│   ├── step3_best_params.json           # Grid-search winner
│   ├── step3_grid_search_results.csv    # All grid-search combos
│   ├── step3_topics_over_time.csv       # Topic frequency per year
│   ├── step4_evaluation_results.csv     # Per-topic BERTScore F1 + eval-chunk count
│   ├── step4_evaluation_set.csv         # Labeled evaluation rows
│   ├── models/                          # Saved BERTopic engine
│   └── visualizations/                  # Interactive HTML charts
├── .streamlit/config.toml               # Dashboard theme settings
├── keyword_categories.json              # Hand-curated reputation-risk keyword dictionary
├── dictionary-documentation.md          # How the dictionary was built
├── requirements.txt
└── README.md
```

## Notes on the data

- **Complete panel.** Every selected company filed a 10-K in **every year 2010–2025**, so the
  dataset is balanced and gap-free across the full study period. (2026 is excluded because its
  filings are still arriving, which would leave the final year incomplete.)
- **Sector balance.** Exactly 10 companies per GICS sector, drawn with a fixed random seed, so no
  single industry dominates the discovered topics.
- **No stop-word removal in preprocessing.** `step2_chunks_clean.csv` has one text column, `text`,
  holding the natural-language chunk that BERTopic embeds. The sentence-transformer needs real
  grammar and context; stop words are removed later, in BERTopic's `CountVectorizer`, so they don't
  appear as topic keywords.
- **`data/step4_corpus_sample_150_manual.csv` contains 150 hand-assigned labels.** Rerunning
  `make_corpus_sample.py` writes a fresh *unlabeled* sample to `data/processed/` — never
  overwrite the manual file with it.

## Limitations

- **Roughly a third of chunks are left unassigned.** HDBSCAN labels low-density points as noise
  rather than forcing them into a topic. This keeps topics sharper, but means a substantial share
  of the filtered text is not represented in the results.
- **The evaluation set is small** — 150 chunks against ~15,000 modelled ones — and was labelled by
  a single annotator, so no inter-annotator agreement can be reported.
- **Category boundaries are interpretive.** Some dictionary categories inherited from the source
  literature (notably credit, liquidity and market risk) sit at the edge of what counts as
  *reputational* risk.

## References

- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv:2203.05794.* https://arxiv.org/abs/2203.05794
- Hanay, U., İnce, H., & Işık, G. (2024). Identifying Key Factors of Reputational Risk in Finance Sector Using a Linguistic Fuzzy Modeling Approach. *Systems, 12*(10), 440. https://doi.org/10.3390/systems12100440
- Perera, S., Jin, X., Maurushat, A., & Opoku, D.-G. J. (2022). Factors Affecting Reputational Damage to Organisations Due to Cyberattacks. *Informatics, 9*(1), 28. https://doi.org/10.3390/informatics9010028
- Rajagopal, V., Shanmugam, P. V., & Nandre, R. (2022). Quantifying reputation risk using a fuzzy cognitive map: A case of a pharmaceutical supply chain. *Journal of Advances in Management Research, 19*(1), 78–105. https://doi.org/10.1108/JAMR-08-2020-0203
- Tonello, M. (2007). *Reputation Risk: A Corporate Governance Perspective* (Research Report R-1412-07-WG). The Conference Board.
- Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: Evaluating Text Generation with BERT. *arXiv:1904.09675.* https://arxiv.org/abs/1904.09675
- Zhu, X., Wang, Y., & Li, J. (2022). What drives reputational risk? Evidence from textual risk disclosures in financial statements. *Humanities and Social Sciences Communications, 9*(1). https://doi.org/10.1057/s41599-022-01341-y

---

Built as a 5-person university group project.
