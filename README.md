# Reputational Risk Topic Modelling in SEC 10-K Filings

**Tracking how 109 S&P 500 companies describe reputational risk across 16 years of annual reports, using dynamic topic modelling with BERTopic.**

University group project (5 people) · NLP Lab, HWR Berlin (*Topic Modelling for Reputational Event Categorisation*) · my focus: Streamlit dashboard and evaluation → [details](#my-contribution)

![BERTopic](https://img.shields.io/badge/BERTopic-0.17-1F3A5F)
![Data](https://img.shields.io/badge/Data-SEC_EDGAR-2E6F7E)

[![Dashboard: topics over time](docs/images/dashboard_trends.png)](https://llm-topic-modeling.onrender.com)

*Topics over time in the [live dashboard](https://llm-topic-modeling.onrender.com): absolute chunk counts per topic and year. The total number of chunks per year grows from 567 (2010) to 1,388 (2025).*

### ▶ [Explore the interactive dashboard →](https://llm-topic-modeling.onrender.com)

*Hosted on Render's free tier: the first load after a period of inactivity can take up to a minute.*

---

## At a glance

| | |
|---|---|
| **Companies** | 110 S&P 500 companies sampled, 10 per GICS sector (11 sectors); 109 with extracted filings |
| **Period** | 2010–2025, one 10-K per company per year |
| **Filings** | 1,661 of 1,760 Item 1A sections extracted (94%) |
| **Text** | 76,581 paragraph chunks → **14,923** that contain at least one dictionary phrase |
| **Keyword dictionary** | 14 risk categories, 358 phrases from 5 academic papers |
| **Model** | BERTopic + dynamic topic modelling, tuned over 36 configurations → **29 topics** (29.4% of chunks unassigned) |
| **Evaluation** | 150 hand-labelled chunks · mean BERTScore F1 **0.792** |
| **Interface** | [Streamlit dashboard](https://llm-topic-modeling.onrender.com) with four tabs, deployed on Render |
| **Tech stack** | Python · pandas · sentence-transformers · UMAP · HDBSCAN · BERTopic · bert-score · Streamlit · Plotly |

## The problem

Reputational risk is *"the risk associated with unfavorable perception by clients, counterparties, shareholders, investors, debt holders, market analysts, other key parties, or regulators"* (Hanay et al., 2024). It rarely appears on its own. It is triggered by underlying events such as data breaches, product recalls, regulatory fines or misconduct (Eckert, 2017), and it affects stock prices, revenue and credit ratings (Gatzert, 2015).

US-listed companies must describe their material risks in **Item 1A ("Risk Factors")** of the annual 10-K report. That makes Item 1A a standardised, year-by-year record of what companies themselves consider threatening. But it runs to thousands of pages across a large sample, far too much to read by hand.

**Research question:** *Can BERTopic identify and track reputational risk categories in SEC filings from 2010 to 2025?*

## Pipeline

The seven steps of the project, as shown in the dashboard. **Scroll sideways** to follow the pipeline, or **click the image** to open it full size and zoom in. The bold labels between the steps show how much data passes on; the keyword dictionary (top) is built in parallel, filters the text in step 4 and provides the label set for the hand-labelled gold standard in step 6.

<table><tr><td>
<a href="docs/images/pipeline.png?raw=true"><img src="docs/images/pipeline.png" width="2135" alt="Pipeline: 1 company selection, 2 keyword dictionary, 3 Item 1A extraction, 4 preprocessing, 5 dynamic topic modelling, 6 evaluation, 7 Streamlit dashboard"></a><br><sub>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</sub>
</td></tr></table>

*File prefixes follow the code's own numbering: `step1` = company selection and extraction, `step2` = preprocessing, `step3` = model, `step4` = evaluation.*

## Results

The model found **29 topics** in the 14,923 filtered chunks, spanning themes such as cybersecurity and data privacy, product and health regulation, environmental and energy regulation, and governance and anti-bribery compliance. 29.4% of chunks were not assigned to any topic. Topic frequencies are tracked per year, so each topic can be followed across 2010–2025 in the dashboard.

Topics are named by their highest-weighted c-TF-IDF keywords rather than by hand, so each label reflects the vocabulary the model actually learned. The ten largest topics:

| Topic | Label (generated by the model) | Chunks |
|---|---|---|
| 0 | Environmental Gas Energy Regulations | 1,858 |
| 1 | Product Products Health Laws | 1,228 |
| 2 | Information Systems Security Attacks | 1,138 |
| 3 | Data Privacy Information Security | 547 |
| 4 | Foreign Currency Countries Operations | 535 |
| 5 | Properties Tenants Tenant Bankruptcy | 468 |
| 6 | Products Product Consumer Packaging | 402 |
| 7 | Goodwill Impairment Assets Intangible | 381 |
| 8 | Food Concepts Restaurants Restaurant | 374 |
| 9 | Debt Indebtedness Credit Capital | 302 |

The full list of 29 topics is in [`outputs/step4_evaluation_results.csv`](outputs/step4_evaluation_results.csv).

**Top words per topic** (c-TF-IDF weights, from the dashboard):

![Top words per topic](docs/images/dashboard_topic_words.png)

**Sample chunks per topic.** The dashboard shows real text chunks the model assigned to each topic:

![Sample chunks per topic](docs/images/dashboard_sample_chunks.png)

## Method: key design decisions

The diagram above shows *what* happens in each step. This section explains *why*.

### 1 · Company selection
Only companies that filed a 10-K in **every year from 2010 to 2025** were eligible, so the dataset is balanced and gap-free across the full study period. 2026 is excluded because its filings are still arriving, which would leave the final year incomplete. Sampling the same number of companies per GICS sector keeps any single industry from dominating the topics. ([`notebooks/step1_explore_companies.ipynb`](notebooks/step1_explore_companies.ipynb))

### 2 · Keyword dictionary
Reputational risk is rarely named directly; it is triggered by events such as product failures, data breaches or misconduct. The dictionary therefore covers these underlying categories, taken from the literature (Tonello 2007; Zhu et al. 2022; Rajagopal et al. 2022; Perera et al. 2022; Hanay et al. 2024), rather than terms like "reputational risk" alone. The full process, including the LLM prompts used for enrichment, is documented in [`dictionary-documentation.md`](dictionary-documentation.md); the dictionary itself is [`keyword_categories.json`](keyword_categories.json).

**Category activity by sector.** Which sectors mention each risk category most: chunk counts grouped by category and sector (from the dashboard).

![Category activity by sector](docs/images/dashboard_sector_heatmap.png)

### 3 · Item 1A extraction
([`src/step1_edgar.py`](src/step1_edgar.py), [`notebooks/step1_extraction_pipeline.ipynb`](notebooks/step1_extraction_pipeline.ipynb))

<details>
<summary>Two problems that had to be solved</summary>

- **Incomplete filing histories.** EDGAR's submissions feed returns only a company's most recent ~1,000 filings. For very active filers such as banks, this silently cuts off history before 2010. The extractor pages through EDGAR's archived filing index to recover the full history.
- **No fixed 10-K layout.** "Item 1A" also appears in tables of contents and cross-references. The extractor therefore builds every candidate section, keeps the longest one that ends at a following section header, and rejects anything under 1,000 characters.
</details>

### 4 · Preprocessing
([`src/step2_preprocess.py`](src/step2_preprocess.py), [`src/step2_keyword_filter.py`](src/step2_keyword_filter.py))

- **Why only structural cleaning:** the sentence-transformer embeds meaning from natural language, so lowercasing, stop-word removal or lemmatisation would remove signal, not noise. Stop words are removed later, only for the topic keywords.
- **Why chunk:** one Item 1A section contains 20–40 distinct risks, and a single embedding per section would blur them into one average. Splitting at paragraph boundaries keeps roughly one risk factor per chunk. The 400-word cap sits just above the 90th percentile of paragraph length ([analysis](data/processed/step2_chunk_size_analysis.md), [histogram](data/processed/step2_paragraph_length_distribution.png)).
- **Why filter before modelling:** keeping only chunks with a dictionary phrase removes boilerplate, so the model clusters reputational risk language instead of generic risk text. 14,939 chunks matched; 14,923 remain after removing duplicates.

### 5 · BERTopic + dynamic topic modelling
([`src/step3_model.py`](src/step3_model.py), [`src/step3_tune_hyperparameters.py`](src/step3_tune_hyperparameters.py))

HDBSCAN does not need the number of topics in advance, so the categories can emerge from the data. Fitting topic frequencies per filing year (`topics_over_time`) shows how each topic develops over 2010–2025 instead of one static snapshot.

<details>
<summary>Hyperparameter search</summary>

36 combinations of `n_neighbors` (25, 30, 35), `min_cluster_size` (40, 50, 60, 70) and `min_samples` (5, 10, default) were compared. Each was scored with an NPMI topic-coherence measure implemented from scratch, restricted to solutions with at most 50% unassigned text and 10–80 topics. The winner was `n_neighbors=25`, `min_cluster_size=70`, `min_samples=default` (all results: [`outputs/step3_grid_search_results.csv`](outputs/step3_grid_search_results.csv)).
</details>

## Evaluation

**Gold standard.** 150 randomly drawn chunks (1% of the filtered corpus) were labelled by hand with one or more of the 14 dictionary categories ([`data/step4_corpus_sample_150_manual.csv`](data/step4_corpus_sample_150_manual.csv)). Chunks with several labels are split into one row per label, which gives 176 rows.

**Metric.** The 29 discovered topics and the 14 predefined categories have no one-to-one mapping, so exact label matching does not work. Instead, BERTScore (Zhang et al., 2020) compares the *meaning* of each chunk's predicted topic keywords with the keyword list of the category a human assigned ([`src/step4_evaluate.py`](src/step4_evaluate.py)). It works on contextual embeddings of a pretrained transformer (roberta-large, the bert-score default for English), which makes it more robust than exact string matching.

**Result.** The mean BERTScore F1 per topic is **0.792**. 27 of the 29 topics have at least one manually labelled chunk; the other two have no score, which is a gap in evaluation-set coverage, not an error.

**Per-topic metrics** (from the dashboard):

![Per-topic BERTScore](docs/images/dashboard_topic_metrics.png)

**Manual label vs. model topic.** Compares, chunk by chunk, the category a human assigned with the topic the model predicted. Because the two taxonomies differ (29 model topics vs. 14 manual categories), this shows alignment patterns rather than exact matches.

![Manual label vs. model topic](docs/images/dashboard_label_vs_topic.png)

## Dashboard

The [Streamlit dashboard](https://llm-topic-modeling.onrender.com) ([`app/app.py`](app/app.py)) follows the pipeline, one tab per stage:

| Tab | What it shows |
|---|---|
| **① Data** | Corpus overview: chunks per sector and year, company coverage |
| **② Keyword Dictionary** | Category frequencies, sector heatmap, mentions over time, full keyword reference (filterable by sector and company) |
| **③ Model Results** | *Trends*: topics over time · *Explorer*: top words and example chunks per topic, activity heatmap · *Map*: intertopic distance map |
| **④ Evaluation** | Per-topic BERTScore, manual labels vs. predicted topics |

The dashboard reads only precomputed outputs, so it runs without the modelling dependencies.

## My contribution

This was a five-person group project (Christina, Daphne, MiJou, Lasse, Christopher) for the NLP Lab at the Berlin School of Economics and Law (HWR Berlin), supervised by Prof. Dr. Diana Hristova. The overall pipeline design was developed jointly in weekly team meetings throughout the semester.

My own focus was:
- **Streamlit dashboard:** design and implementation of the interactive interface ([`app/app.py`](app/app.py)) and its deployment.
- **Evaluation:** the gold-standard evaluation and the BERTScore comparison between model topics and human labels.
- **Pipeline design:** shaping the overall process together with the team, from company selection to evaluation.

## Run it yourself

**Dashboard only** (reads the precomputed outputs in this repository):

The repository includes all intermediate data (~400 MB), which is why the dashboard runs without re-running the pipeline.

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

The hosted version is deployed on Render; the service is configured in [`render.yaml`](render.yaml).

**Full pipeline** (requires Python ≥ 3.11 because of pandas 3; run all commands from the repository root):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Step | Command | Main output |
|---|---|---|
| 1 · Extraction | run `notebooks/step1_explore_companies.ipynb`, then `notebooks/step1_extraction_pipeline.ipynb` | `data/item1a/`, `data/step1_corpus.csv` |
| 2 · Preprocessing | `python -m src.step2_preprocess` → `python -m src.step2_keyword_filter` | `data/processed/step2_filtered_corpus.csv` |
| 3 · Model | `python src/step3_model.py` (caches embeddings) → `python src/step3_tune_hyperparameters.py` → `python src/step3_model.py` (uses tuned parameters) → `python src/step3_visualize.py` | `outputs/models/`, `outputs/step3_topics_over_time.csv`, `outputs/visualizations/` |
| 4 · Evaluation | `python src/step4_evaluate.py` | `outputs/step4_evaluation_results.csv`, `outputs/step4_evaluation_set.csv` |

`python -m src.step3_sync_assignments` rebuilds the topic column of `data/processed/step3_corpus_with_bert_topics.csv` from the saved model in `outputs/models/`, so the corpus always matches the model the dashboard uses.

Note: UMAP results can differ slightly between machines and library versions, so a fresh model run may produce somewhat different topics and numbers.

## Repository structure

```
├── app/                    Streamlit dashboard (+ its own minimal requirements.txt)
├── notebooks/              Step 1: company selection and Item 1A extraction
├── src/
│   ├── step1_edgar.py              EDGAR client: filing lists, download, Item 1A extraction
│   ├── step2_preprocess.py         Cleaning and chunking
│   ├── step2_keyword_filter.py     Keep chunks that match the dictionary
│   ├── step2_analyze_chunk_size.py Chunk-length analysis behind the 20–400-word thresholds
│   ├── step3_model.py              BERTopic + dynamic topics
│   ├── step3_tune_hyperparameters.py   Grid search with NPMI coherence
│   ├── step3_visualize.py          Interactive Plotly charts
│   ├── step3_sync_assignments.py   Rebuild corpus topics from the saved model
│   ├── step4_evaluate.py           BERTScore evaluation against the gold standard
│   ├── make_corpus_sample.py       Draws the 150-chunk evaluation sample
│   ├── make_keyword_csv.py         Exports the keyword dictionary to CSV
│   └── make_keyword_excel.py       Exports the keyword dictionary to Excel
├── data/
│   ├── item1a/             Extracted Item 1A text, one file per company and year
│   ├── processed/          Chunks, filtered corpus, embeddings, corpus with topics
│   └── step4_corpus_sample_150_manual.csv   Hand-labelled gold standard
├── outputs/                Saved model, topics over time, evaluation results, HTML charts
├── docs/images/            Dashboard screenshots used in this README
├── keyword_categories.json Reputational risk keyword dictionary
└── dictionary-documentation.md   How the dictionary was built
```

## Limitations and next steps

- **Overlapping dictionary categories.** *Cybersecurity & Data Privacy* and *Data/Privacy Breaches* cover similar ground. This leads to an imbalanced sample distribution, a biased gold set and unstable BERTScore matching. The dictionary should be refined before further labelling and evaluation.
- **The evaluation compares keywords with keywords**, which gives limited semantic context. Alternatives are comparing each chunk's text with the topic's representative documents, or sentence embeddings with cosine similarity.
- **Single annotator, fixed categories.** The gold standard was labelled by one person and only with the 14 predefined categories, which risks subjective bias and missing emerging patterns. Improvements: multiple annotators with inter-annotator agreement, open-ended labelling of a subset, and involving domain experts (finance professionals).
- **Unassigned text.** HDBSCAN labels low-density chunks as noise instead of forcing them into a topic. This keeps topics sharper, but 29.4% of the filtered text is not represented in the results.
- **Category boundaries are interpretive.** Some dictionary categories inherited from the source literature, notably credit, liquidity and market risk, lie at the edge of what counts as *reputational* risk.

## References

- Eckert, C. (2017). Corporate reputation and reputation risk: Definition and measurement from a (risk) management perspective. *The Journal of Risk Finance, 18*(2), 145–158.
- Gatzert, N. (2015). The impact of corporate reputation and reputation damaging events on financial performance: Empirical evidence from the literature. *European Management Journal, 33*(6), 485–499. https://doi.org/10.1016/j.emj.2015.10.001
- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv:2203.05794.* https://arxiv.org/abs/2203.05794
- Hanay, U., İnce, H., & Işık, G. (2024). Identifying Key Factors of Reputational Risk in Finance Sector Using a Linguistic Fuzzy Modeling Approach. *Systems, 12*(10), 440. https://doi.org/10.3390/systems12100440
- Perera, S., Jin, X., Maurushat, A., & Opoku, D.-G. J. (2022). Factors Affecting Reputational Damage to Organisations Due to Cyberattacks. *Informatics, 9*(1), 28. https://doi.org/10.3390/informatics9010028
- Rajagopal, V., Shanmugam, P. V., & Nandre, R. (2022). Quantifying reputation risk using a fuzzy cognitive map: A case of a pharmaceutical supply chain. *Journal of Advances in Management Research, 19*(1), 78–105. https://doi.org/10.1108/JAMR-08-2020-0203
- Tonello, M. (2007). *Reputation Risk: A Corporate Governance Perspective* (Research Report R-1412-07-WG). The Conference Board. https://www.conference-board.org/publications/publicationdetail.cfm?publicationid=1390
- Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: Evaluating Text Generation with BERT. *arXiv:1904.09675.* https://arxiv.org/abs/1904.09675
- Zhu, X., Wang, Y., & Li, J. (2022). What drives reputational risk? Evidence from textual risk disclosures in financial statements. *Humanities and Social Sciences Communications, 9*(1). https://doi.org/10.1057/s41599-022-01341-y
