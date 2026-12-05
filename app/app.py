import ast
import json
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH       = BASE_DIR / "data" / "processed" / "step3_corpus_with_bert_topics.csv"
EVAL_PATH         = BASE_DIR / "outputs" / "step4_evaluation_results.csv"
TOPICS_TIME_PATH  = BASE_DIR / "outputs" / "step3_topics_over_time.csv"
DISTANCE_MAP_PATH = BASE_DIR / "outputs" / "visualizations" / "intertopic_distance_map.html"
BARCHARTS_PATH    = BASE_DIR / "outputs" / "visualizations" / "topic_barcharts.html"
SELECTED_COMPANIES_PATH = BASE_DIR / "data" / "step1_selected_companies.csv"
KEYWORD_CATEGORIES_PATH = BASE_DIR / "keyword_categories.json"
EVAL_SET_PATH = BASE_DIR / "outputs" / "step4_evaluation_set.csv"
GRID_SEARCH_PATH = BASE_DIR / "outputs" / "step3_grid_search_results.csv"
FILING_INDEX_PATH = BASE_DIR / "data" / "step1_filing_index.csv"

# ── Pipeline overview (rendered at the top of the page) ──────────────────────────
# Main data flow: (number, headline, bullet points, code, label of the arrow to the next step).
PIPELINE_STEPS = [
    ("1", "Company selection",
     ["S&P 500: 503 companies",
      "Filter: a 10-K filed every year 2010–2025 → 396 eligible",
      "Random sample, 10 per GICS sector (fixed seed)"],
     "notebooks/step1_explore_companies.ipynb", "110 companies × 16 years"),
    ("3", "Item 1A extraction",
     ["SEC EDGAR API: filing index + 10-K HTML",
      "Locate “Risk Factors”: longest candidate up to the next item, ≥ 1,000 characters",
      "1,661 of 1,760 filings extracted (94%)"],
     "src/step1_edgar.py", "1,661 risk sections"),
    ("4", "Preprocessing",
     ["Structural cleaning only (page numbers, headers, broken lines)",
      "Chunking: 1 paragraph ≈ 1 risk factor; < 20 words dropped, > 400 split → 76,581 chunks",
      "Keyword filter: keep chunks with ≥ 1 dictionary phrase (19.5%)"],
     "src/step2_preprocess.py · src/step2_keyword_filter.py", "14,939 chunks"),
    ("5", "Dynamic topic modelling",
     ["Remove 16 duplicates → 14,923 chunks",
      "Embed: all-mpnet-base-v2",
      "Reduce: UMAP (5 dimensions) · Cluster: HDBSCAN",
      "Tune: 36 configurations, NPMI coherence",
      "Label: c-TF-IDF keywords · frequency per year"],
     "src/step3_model.py · src/step3_tune_hyperparameters.py", "29 topics · 29.4% unassigned"),
    ("6", "Evaluation",
     ["150 random chunks (1%) labelled by hand → 176 label rows",
      "Label set: the 14 dictionary categories (step 2)",
      "Predicted topic per chunk",
      "BERTScore F1: topic keywords vs. category keywords",
      "Mean F1 per topic: 0.792"],
     "src/step4_evaluate.py", "outputs of steps 1–6"),
    ("7", "Streamlit dashboard",
     ["① Data · ② Keyword Dictionary",
      "③ Model Results: Trends · Explorer · Map",
      "④ Evaluation"],
     "app/app.py", None),
]
# Side input: feeds the keyword filter (step 4) and the gold-standard labels (step 6).
PIPELINE_DICTIONARY = (
    "2", "Keyword dictionary (parallel input)",
    ["5 papers on reputational risk",
     "Merged into 14 categories, generic terms removed",
     "Extended with 10-K phrasing (LLM-assisted) → 358 phrases"],
    "keyword_categories.json",
)

# Muted, professional palette for multi-line charts (many series)
MUTED_PALETTE = px.colors.qualitative.Prism

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Reputational Event Categorisation", layout="wide")

# ── Custom styling: tabs, KPI cards, dividers ───────────────────────────────────
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {
    max-width: min(90%, 1400px);
}
.stTabs [data-baseweb="tab-list"] {
    background-color: #F0F2F5;
    padding: 8px !important;
    border-radius: 10px !important;
    gap: 6px !important;
}
.stTabs [data-baseweb="tab"] {
    height: 52px !important;
    padding: 0 26px !important;
    border-radius: 8px !important;
    color: #5A6572;
    font-weight: 700 !important;
    font-size: 18px !important;
    transition: background-color 0.15s ease, color 0.15s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(74, 144, 217, 0.12);
    color: #3A7BC0;
}
.stTabs [aria-selected="true"] {
    background-color: #4A90D9 !important;
    color: #FFFFFF !important;
    box-shadow: 0 2px 6px rgba(74, 144, 217, 0.35);
}
.stTabs [aria-selected="true"]:hover {
    background-color: #4A90D9 !important;
    color: #FFFFFF !important;
}
.stTabs .stTabs [data-baseweb="tab-list"] {
    background-color: #E8ECF0;
    padding: 6px !important;
    border-radius: 10px !important;
    gap: 4px !important;
}
.stTabs .stTabs [data-baseweb="tab"] {
    height: 40px !important;
    padding: 0 18px !important;
    border-radius: 8px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    background-color: transparent;
}
.stTabs .stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(74, 144, 217, 0.12);
    color: #3A7BC0;
}
.stTabs .stTabs [aria-selected="true"] {
    background-color: #4A90D9 !important;
    color: #FFFFFF !important;
    font-weight: 700;
    box-shadow: 0 2px 5px rgba(74, 144, 217, 0.3);
}
.stTabs .stTabs [aria-selected="true"]:hover {
    background-color: #4A90D9 !important;
    color: #FFFFFF !important;
}
[data-testid="stMetric"] {
    background-color: #F5F7FA;
    border: 1px solid #E1E6EB;
    border-radius: 10px;
    padding: 14px 16px;
}
[data-testid="stMetricLabel"] {
    color: #6B7684;
}
[data-testid="stMetricValue"] {
    color: #1F2937;
    font-weight: 400;
}
hr {
    border-color: #E1E6EB !important;
}
div[class*="st-key-pipeline_overview"] [data-testid="stExpander"] details {
    border-color: #CDD3DA;
}
div[class*="st-key-pipeline_overview"] [data-testid="stExpander"] summary {
    background-color: #EEF0F3;
    padding-top: 14px;
    padding-bottom: 14px;
}
div[class*="st-key-pipeline_overview"] [data-testid="stExpander"] summary p {
    font-size: 20px;
    font-weight: 700;
    color: #1F2937;
}
div[class*="st-key-methodology_"] [data-testid="stExpander"] summary p {
    font-size: 14px;
    font-weight: 600;
    color: #3A4652;
}
div[class*="st-key-methodology_"] [data-testid="stExpanderDetails"] p,
div[class*="st-key-methodology_"] [data-testid="stExpanderDetails"] li {
    font-size: 14px;
    line-height: 1.55;
}
</style>
""", unsafe_allow_html=True)

st.title("Topic Modelling for Reputational Event Categorisation")
st.caption("Dynamic topic modeling of reputational risk in SEC 10-K filings, S&P 500 companies, 2010 to 2025")
st.markdown(
    "> Reputational risk is \"the risk associated with unfavorable perception by clients, "
    "counterparties, shareholders, investors, debt holders, market analysts, other key parties, "
    "or regulators that may have an adverse impact on a bank's capacity to maintain current or "
    "forge new business relationships and continue to access funding sources.\"\n"
    "> — Hanay et al. (2024)"
)
st.write(
    "This dashboard applies Dynamic Topic Modeling (BERTopic) to the Item 1A Risk Factors "
    "sections of SEC 10-K annual reports to identify and track emerging reputational risk "
    "categories over time. It combines two views of the same corpus: a predefined, "
    "literature-derived keyword dictionary that also determines which chunks the BERTopic "
    "model trains on, and topics the model discovers automatically within that filtered "
    "corpus. Model quality is assessed against a manually labeled gold standard."
)

def _pipeline_card(number, headline, bullets, code, extra_class=""):
    items = "".join(f"<li>{b}</li>" for b in bullets)
    # One file per line; long paths may only wrap after a "/".
    files = "".join(
        f"<div>{path.replace('/', '/<wbr>')}</div>" for path in code.split(" · ")
    )
    return (
        f"<div class='pl-card {extra_class}'>"
        f"<div class='pl-head'><span class='pl-num'>{number}</span>{headline}</div>"
        f"<ul>{items}</ul><div class='pl-code'>{files}</div></div>"
    )


def render_pipeline():
    """Horizontally scrollable overview of the pipeline steps."""
    # Grid columns: card, arrow, card, arrow, ... (one card per main step).
    n = len(PIPELINE_STEPS)
    card_w, arrow_w = 250, 120
    columns = " ".join([f"{card_w}px", f"{arrow_w}px"] * (n - 1) + [f"{card_w}px"])
    cells = []
    for i, (num, head, bullets, code, arrow) in enumerate(PIPELINE_STEPS):
        col = 2 * i + 1
        cells.append(f"<div style='grid-row:2;grid-column:{col}'>"
                     f"{_pipeline_card(num, head, bullets, code)}</div>")
        if arrow is not None:
            cells.append(f"<div class='pl-arrow' style='grid-row:2;grid-column:{col + 1}'>"
                         f"<span>{arrow}</span><div class='pl-line'>→</div></div>")
    # The dictionary sits above preprocessing (step 4): it filters the chunks there and
    # a dashed connector carries it on to evaluation (step 6) as the label set.
    num, head, bullets, code = PIPELINE_DICTIONARY
    pre_col = 2 * [s[0] for s in PIPELINE_STEPS].index("4") + 1
    eval_col = 2 * [s[0] for s in PIPELINE_STEPS].index("6") + 1
    cells.append(
        f"<div class='pl-dict' style='grid-row:1;grid-column:{pre_col}'>"
        f"{_pipeline_card(num, head, bullets, code, 'pl-input')}"
        f"<div class='pl-feed'>↓ filter</div></div>"
    )
    half_card = card_w // 2
    cells.append(
        f"<div class='pl-connector' style='grid-row:1;grid-column:{pre_col + 1} / {eval_col + 1}'>"
        f"<div class='pl-h' style='right:{half_card}px'></div>"
        f"<div class='pl-h-label' style='right:{half_card}px'>label set for the gold standard</div>"
        f"<div class='pl-v' style='right:{half_card}px'></div>"
        f"<div class='pl-v-head' style='right:{half_card - 6}px'>▼</div></div>"
    )
    st.markdown(
        """
<style>
.pl-outer { position: relative; }
.pl-outer::after { content: ""; position: absolute; top: 0; right: 0; bottom: 14px; width: 48px;
                   pointer-events: none;
                   background: linear-gradient(to right, rgba(255,255,255,0), #FFFFFF); }
/* Streamlit makes scrollbars thin and transparent globally; reset that here so the
   ::-webkit-scrollbar styles apply (Chrome/Safari) and the scrollbar stays visible. */
.pl-wrap { overflow-x: auto; padding: 4px 2px 12px;
           scrollbar-width: auto !important; scrollbar-color: auto !important; }
@supports not selector(::-webkit-scrollbar) {
  .pl-wrap { scrollbar-width: thin !important; scrollbar-color: #A9B2BC #EEF0F3 !important; }
}
.pl-wrap::-webkit-scrollbar { height: 10px; }
.pl-wrap::-webkit-scrollbar-track { background: #EEF0F3; border-radius: 5px; }
.pl-wrap::-webkit-scrollbar-thumb { background: #A9B2BC; border-radius: 5px; }
.pl-dict { display: flex; flex-direction: column; }
.pl-feed { text-align: center; font-size: 12px; font-weight: 600; color: #3A4652; padding-top: 4px; }
.pl-connector { position: relative; }
.pl-h { position: absolute; left: 0; top: 45%; border-top: 2px dashed #8A94A0; }
.pl-h-label { position: absolute; left: 0; top: calc(45% - 22px); text-align: center;
              font-size: 12px; font-weight: 600; color: #3A4652; }
.pl-v { position: absolute; top: 45%; bottom: 8px; border-left: 2px dashed #8A94A0; }
.pl-v-head { position: absolute; bottom: -6px; font-size: 12px; color: #8A94A0; }
.pl-grid { display: grid; gap: 10px 0; align-items: stretch; width: max-content; }
.pl-card { background: #EEF0F3; border: 1px solid #CDD3DA; border-radius: 10px;
           padding: 12px 14px; height: 100%; box-sizing: border-box; }
.pl-card.pl-input { background: #E2E6EB; border-style: dashed; height: auto; }
.pl-head { font-weight: 700; font-size: 15px; color: #1F2937; margin-bottom: 6px; }
.pl-num { display: inline-block; min-width: 22px; height: 22px; line-height: 22px;
          margin-right: 8px; border-radius: 11px; background: #5A6572; color: #FFFFFF;
          font-size: 12px; text-align: center; }
.pl-card ul { margin: 0 0 8px 0; padding-left: 18px; }
.pl-card li { font-size: 13px; line-height: 1.4; color: #3A4652; margin-bottom: 3px; }
.pl-code { font-family: monospace; font-size: 11.5px; color: #6B7684; }
.pl-arrow { display: flex; flex-direction: column; justify-content: center;
            align-items: center; text-align: center; padding: 0 6px; }
.pl-arrow span { font-size: 12px; color: #3A4652; font-weight: 600; line-height: 1.3; }
.pl-line { font-size: 26px; color: #8A94A0; line-height: 1; }
</style>
"""
        f"<div class='pl-outer'><div class='pl-wrap'>"
        f"<div class='pl-grid' style='grid-template-columns:{columns}'>"
        + "".join(cells)
        + "</div></div></div>",
        unsafe_allow_html=True,
    )


with st.container(key="pipeline_overview"):
    with st.expander("**How the pipeline works: 7 steps from SEC filings to topics**", expanded=False):
        st.caption("Scroll sideways to see all steps. Arrows show how much data passes to the next step.")
        render_pipeline()

# ── Data loaders ───────────────────────────────────────────────────────────────
@st.cache_data
def load_corpus() -> pd.DataFrame:
    df = pd.read_csv(CORPUS_PATH, dtype={"cik": str})
    df["matched_categories"] = df["matched_categories"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else []
    )
    return df


@st.cache_data
def load_eval() -> pd.DataFrame:
    return pd.read_csv(EVAL_PATH)


@st.cache_data
def load_topics_over_time(eval_df: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(TOPICS_TIME_PATH)
    df = df.rename(columns={"Topic": "topic_id", "Frequency": "frequency", "Timestamp": "year"})
    df = df[df["topic_id"] != -1]
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    label_map = eval_df.set_index("topic_id")["topic_label"].to_dict()
    df["topic_label"] = df["topic_id"].map(label_map).fillna(df["topic_id"].astype(str))
    return df


@st.cache_data
def load_distance_map() -> str:
    return DISTANCE_MAP_PATH.read_text(encoding="utf-8")


@st.cache_data
def load_barcharts() -> str:
    return BARCHARTS_PATH.read_text(encoding="utf-8")


@st.cache_data
def build_labeled_distance_map(html_str: str, eval_df: pd.DataFrame) -> str:
    for _, row in eval_df.iterrows():
        old = f'"Topic {int(row["topic_id"])}"'
        new = f'"Topic {int(row["topic_id"])}: {row["topic_label"]}"'
        html_str = html_str.replace(old, new)
    return html_str


@st.cache_data
def load_selected_companies() -> pd.DataFrame:
    return pd.read_csv(SELECTED_COMPANIES_PATH)


@st.cache_data
def load_keyword_categories() -> dict:
    with open(KEYWORD_CATEGORIES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_eval_set() -> pd.DataFrame:
    return pd.read_csv(EVAL_SET_PATH)


@st.cache_data
def load_grid_search() -> pd.DataFrame:
    return pd.read_csv(GRID_SEARCH_PATH)


@st.cache_data
def load_filing_index() -> pd.DataFrame:
    return pd.read_csv(FILING_INDEX_PATH)


# ── Load data ──────────────────────────────────────────────────────────────────
with st.spinner("Loading corpus..."):
    corpus_df = load_corpus()
    eval_df   = load_eval()
    tot_df    = load_topics_over_time(eval_df)

id_to_label = eval_df.set_index("topic_id")["topic_label"].to_dict()
corpus_df["topic_label"] = corpus_df["bertopic_id"].map(id_to_label).fillna("Noise / Unassigned")

# Dynamic counts used in captions
n_model_topics = len(eval_df)
keyword_categories = load_keyword_categories()
n_categories = len(keyword_categories)
n_unassigned = int((corpus_df["bertopic_id"] == -1).sum())
n_assigned = len(corpus_df) - n_unassigned
share_unassigned = n_unassigned / len(corpus_df)

# ── Helper for "select all / clear all" buttons ─────────────────────────────
def _set_all(keys, value):
    for k in keys:
        st.session_state[k] = value


# The keyed container lets the CSS above target only these expanders.
@contextmanager
def methodology_section(key: str, title: str):
    with st.container(key=f"methodology_{key}"):
        with st.expander(title):
            yield


year_min, year_max = int(corpus_df["year"].min()), int(corpus_df["year"].max())
st.markdown(
    "The dashboard is organised in four sections:\n\n"
    f"- **① Data:** the {corpus_df['ticker'].nunique()} companies, sectors and filing years "
    "behind the corpus, and how the risk sections were collected\n"
    f"- **② Keyword Dictionary:** {n_categories} literature-based risk categories, how often "
    "they appear, and how they filter the text passed to the model\n"
    f"- **③ Model Results:** the topics BERTopic discovered, how they change from {year_min} "
    f"to {year_max}, and how they relate to each other\n"
    "- **④ Evaluation:** how well the discovered topics match a manually labeled sample"
)

st.divider()

# ── Top-level thematic sections ─────────────────────────────────────────────
section_data, section_keywords, section_model, section_eval = st.tabs([
    "① Data",
    "② Keyword Dictionary",
    "③ Model Results",
    "④ Evaluation",
])

# ══════════════════════════════════════════════════════════════════════════
# ① DATA
# ══════════════════════════════════════════════════════════════════════════
with section_data:
    st.subheader("Data Explorer")
    st.caption(
        "Overview of the dataset used across this dashboard: the full corpus of Item 1A "
        "Risk Factor text chunks extracted from SEC 10-K filings."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total chunks", f"{len(corpus_df):,}")
    k2.metric("Companies", corpus_df["ticker"].nunique())
    k3.metric("Sectors", corpus_df["sector"].nunique())
    k4.metric("Year range", f"{int(corpus_df['year'].min())}–{int(corpus_df['year'].max())}")

    with methodology_section("data", "Methodology: Data collection and preprocessing"):
        st.markdown(
            "- **Source.** Item 1A (Risk Factors) of annual 10-K filings, retrieved from SEC "
            "EDGAR. This is the section in which companies must disclose their material risks, "
            "which makes it a consistent and comparable text source across companies and years.\n"
            "- **Complete filing history.** EDGAR's standard company feed lists only the ~1,000 "
            "most recent filings. For active filers such as banks this does not reach back to "
            "2010 and would silently drop a decade of reports, so the pipeline pages through "
            "EDGAR's archived filing index for every company.\n"
            "- **Section extraction.** 10-K filings have no fixed layout, and \"Item 1A\" also "
            "appears in the table of contents and in cross-references elsewhere in the document. "
            "The extractor collects every candidate section, keeps the longest one bounded by the "
            "next section header, and rejects anything under 1,000 characters, since the actual "
            "risk section is far longer than any table-of-contents line or reference.\n"
            "- **Chunking.** An Item 1A section typically covers 20 to 40 distinct risks, and "
            "embedding it as a single vector would blur them together. Sections are therefore "
            "split into paragraph-sized chunks of roughly one risk each. Fragments under 20 words "
            "(headers, stray lines) are dropped, and paragraphs over 400 words are split at "
            "sentence boundaries. A sensitivity analysis showed that the 400-word cap affects "
            "only 7.6% of paragraphs (median length: 85 words)."
        )
        filing_counts = load_filing_index()["status"].value_counts()
        success_rate = filing_counts.get("success", 0) / filing_counts.sum()
        st.caption(
            f"Item 1A successfully extracted from {filing_counts.get('success', 0):,} of "
            f"{filing_counts.sum():,} filings ({success_rate:.1%})."
        )

    st.divider()

    with st.container(border=True):
        st.markdown("#### Chunks per sector")
        st.caption(
            "Number of text chunks per GICS sector. Source: `data/processed/step3_corpus_with_bert_topics.csv`, "
            "chunk counts grouped by sector."
        )
        sector_counts = corpus_df["sector"].value_counts().reset_index()
        sector_counts.columns = ["sector", "chunks"]
        fig_sector = px.bar(
            sector_counts, x="chunks", y="sector", orientation="h",
            color_discrete_sequence=["#4A90D9"],
            labels={"chunks": "Chunk count", "sector": "Sector"},
        )
        fig_sector.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_sector, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Chunks per year")
        st.caption(
            "Number of chunks per filing year. Source: `data/processed/step3_corpus_with_bert_topics.csv`, "
            "chunk counts grouped by year."
        )
        year_counts = corpus_df["year"].value_counts().sort_index().reset_index()
        year_counts.columns = ["year", "chunks"]
        fig_year = px.bar(
            year_counts, x="year", y="chunks",
            color_discrete_sequence=["#4A90D9"],
            labels={"chunks": "Chunk count", "year": "Year"},
        )
        st.plotly_chart(fig_year, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Company coverage")
        st.caption(
            "Every company included in the corpus, its sector, filing year range, and number "
            "of 10-K filings processed. Source: `data/step1_selected_companies.csv`."
        )
        companies_df = load_selected_companies()

        with methodology_section("companies", "Methodology: Company selection"):
            n_sectors = companies_df["sector"].nunique()
            st.markdown(
                "- **Current S&P 500 constituents.** Large, publicly listed US companies with "
                "extensive and regularly filed disclosures.\n"
                "- **10-K filed in every year from 2010 to 2025.** Topic trends are only "
                "meaningful if the same companies are observed every year; otherwise a trend "
                "could simply reflect companies entering or leaving the sample. 2026 is excluded "
                "because its filings are still incomplete.\n"
                f"- **Sector-balanced random sample ({len(companies_df) // n_sectors} per sector, "
                "fixed random seed).** Risk language differs strongly between industries, so "
                "balancing the sample prevents a single sector from dominating the topics the "
                "model discovers.\n"
                f"- **Result.** {len(companies_df)} companies across {n_sectors} sectors."
            )

        st.dataframe(
            companies_df[["ticker", "company", "sector", "first_year", "last_year", "n_10k"]]
            .sort_values("company")
            .reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

# ══════════════════════════════════════════════════════════════════════════
# ② KEYWORD DICTIONARY
# ══════════════════════════════════════════════════════════════════════════
with section_keywords:
    st.subheader("Keyword Dictionary")
    st.caption(
        f"This tab explores the corpus through a predefined keyword dictionary: {n_categories} "
        "reputational risk categories, each defined by keywords and phrases derived from the "
        "academic literature (Tonello 2007; Zhu et al. 2022; Rajagopal et al. 2022; Perera "
        "et al. 2022; Hanay et al. 2024). A chunk is matched to a category whenever it "
        "contains one or more of that category's keywords. This is a rule-based, "
        "literature-grounded taxonomy, distinct from the topics discovered automatically by "
        "the BERTopic model in Model Results."
    )

    total_keywords = sum(len(v) for v in keyword_categories.values())
    with methodology_section("dictionary", "Methodology: Dictionary construction"):
        st.markdown(
            "- **Literature sources.** Keywords were extracted manually from five academic "
            "papers that classify corporate and reputational risk from different angles: "
            "Tonello (2007, 19 categories), Zhu et al. (2022, 13), Rajagopal et al. (2022, 12), "
            "Perera et al. (2022, 5) and Hanay et al. (2024, 3). Combining them grounds the "
            "taxonomy in prior research and covers more risk types than any single framework.\n"
            f"- **Consolidation.** The 52 source categories overlap heavily and were merged "
            f"into {n_categories} distinct categories. Generic words such as \"risk\" or "
            "\"failure\" were removed because they would match almost any paragraph, duplicates "
            "were removed, and company-specific case studies were folded into their parent "
            "category.\n"
            "- **LLM-assisted enrichment.** Academic terminology often differs from how companies "
            "phrase risks in their filings. A large language model was therefore used to extend "
            "each category with multi-word phrases found in real 10-K risk disclosures (e.g. "
            "FCPA, going concern, material weakness), specific enough to identify the risk type "
            "while covering wording differences across companies and years.\n"
            "- **Role in the pipeline.** Only chunks matching at least one category are passed "
            "to the topic model. This focuses the model on reputation-relevant disclosures "
            "rather than the full range of risk factors.\n"
            f"- **Result.** {n_categories} categories with {total_keywords} keywords in total."
        )

    exploded = corpus_df.explode("matched_categories")
    exploded = exploded[exploded["matched_categories"].notna() & (exploded["matched_categories"] != "")]

    if exploded.empty:
        st.info("No category data available.")
    else:
        with st.container(border=True):
            st.markdown("#### Chunks per category")
            st.caption(
                f"How many chunks matched each of the {n_categories} risk categories. Built from the "
                "`matched_categories` field, generated by scanning each chunk for keywords "
                "from `keyword_categories.json`. A chunk can match more than one category."
            )
            cat_counts = (
                exploded["matched_categories"].value_counts().reset_index()
                .rename(columns={"matched_categories": "category", "count": "chunks"})
            )
            fig_cat = px.bar(
                cat_counts, x="chunks", y="category", orientation="h",
                labels={"chunks": "Chunk count", "category": "Category"},
                color_discrete_sequence=["#4A90D9"],
            )
            fig_cat.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_cat, use_container_width=True)

        with st.container(border=True):
            st.markdown("#### Category activity by sector")
            st.caption(
                "Which sectors mention each risk category most. Chunk counts grouped by "
                "category and sector, from the same matched-category data as above."
            )
            sector_cat = (
                exploded.groupby(["matched_categories", "sector"]).size().reset_index(name="chunks")
                .pivot(index="matched_categories", columns="sector", values="chunks")
                .fillna(0)
            )
            fig_sector_cat = px.imshow(
                sector_cat,
                labels={"x": "Sector", "y": "Category", "color": "Chunks"},
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_sector_cat.update_layout(height=max(400, len(sector_cat) * 30))
            fig_sector_cat.update_yaxes(tickmode="linear")
            st.plotly_chart(fig_sector_cat, use_container_width=True)

        with st.container(border=True):
            st.markdown("#### Category mentions over time")
            st.caption(
                "How often each category is mentioned per year. Chunk counts grouped by "
                "category and filing year."
            )

            all_categories = sorted(exploded["matched_categories"].unique().tolist())
            cat_keys = [f"cat_time_{c}" for c in all_categories]

            with st.expander("Select categories to display", expanded=False):
                if st.button("Select all categories", key="cat_time_select_all"):
                    _set_all(cat_keys, True)
                if st.button("Clear all categories", key="cat_time_clear_all"):
                    _set_all(cat_keys, False)

                selected_categories = []
                for cat, key in zip(all_categories, cat_keys):
                    if st.checkbox(cat, value=True, key=key):
                        selected_categories.append(cat)

            cat_time_filtered = exploded[exploded["matched_categories"].isin(selected_categories)]
            cat_time = cat_time_filtered.groupby(["matched_categories", "year"]).size().reset_index(name="chunks")

            if not selected_categories:
                st.info("Select one or more categories above to display the chart.")
            elif cat_time.empty:
                st.info("No data for the selected categories.")
            else:
                fig_time = px.line(
                    cat_time, x="year", y="chunks", color="matched_categories", markers=True,
                    color_discrete_sequence=MUTED_PALETTE,
                    labels={"chunks": "Chunk count", "year": "Year", "matched_categories": "Category"},
                )
                fig_time.update_layout(legend_title_text="Category", hovermode="x unified")
                st.plotly_chart(fig_time, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Keyword dictionary reference")
        st.caption(
            "The exact keywords and phrases used to match chunks to a selected category. "
            "Source: `keyword_categories.json`."
        )
        selected_cat = st.selectbox("Select a category", options=sorted(keyword_categories.keys()))
        st.write(", ".join(keyword_categories[selected_cat]))

# ══════════════════════════════════════════════════════════════════════════
# ③ MODEL RESULTS
# ══════════════════════════════════════════════════════════════════════════
# Streamlit can't place content between a tab bar and its panels, so this shared header is
# rendered inside every sub-tab; `suffix` keeps widget keys unique.
def render_model_overview(suffix: str):
    st.subheader("Model Results")
    st.caption(
        f"This section presents the results of the BERTopic model (Grootendorst, 2022): an "
        f"unsupervised, data-driven method that discovered {n_model_topics} distinct topics from "
        "the keyword-filtered chunks, without using the dictionary's category labels. Unlike the "
        "predefined categories in Keyword Dictionary, these topics and their labels emerged "
        "purely from patterns in the language itself."
    )

    m1, m2 = st.columns(2)
    m1.metric("Chunks assigned to a topic", f"{n_assigned:,}")
    m2.metric("Chunks left unassigned", f"{share_unassigned:.1%}")

    with methodology_section(f"model_{suffix}", "Methodology: Model architecture and hyperparameter tuning"):
        st.markdown(
            "- **Embeddings (all-mpnet-base-v2).** A sentence-transformer model represents each "
            "chunk by its meaning rather than its exact words, so similar risks phrased "
            "differently by different companies still end up close together. For this reason "
            "chunks are not lowercased or stop-word-filtered beforehand.\n"
            "- **Dimensionality reduction (UMAP, 5 dimensions, cosine distance).** Density-based "
            "clustering performs poorly on high-dimensional embeddings, so they are compressed "
            "first while preserving their neighbourhood structure.\n"
            "- **Clustering (HDBSCAN).** The number of topics does not need to be fixed in "
            "advance, and chunks that fit no topic are left unassigned instead of being forced "
            f"into one. This is why {share_unassigned:.0%} of the chunks carry no topic: they are "
            "either too unusual or too generic to form a group. It keeps the topics sharper, but "
            "it also means roughly a third of the filtered text is not represented in the "
            "results below.\n"
            "- **Topic representation (c-TF-IDF).** Identifies the words most characteristic of "
            "each cluster. English stop words are removed only at this stage, so they do not "
            "appear as topic keywords.\n"
            "- **Hyperparameter tuning.** 36 combinations of n_neighbors (25/30/35), "
            "min_cluster_size (40/50/60/70) and min_samples (5/10/default) were compared by NPMI "
            "coherence, which measures whether a topic's top words actually co-occur in the 10-K "
            "text and is a common proxy for how interpretable topics are. Only configurations "
            "with at most 50% unassigned chunks and between 10 and 80 topics were eligible, "
            "ruling out results that are too fragmented, too coarse, or leave too much text "
            "unexplained.\n"
            "- **Reproducibility.** Embeddings are cached and UMAP uses a fixed random seed."
        )
        grid_df = load_grid_search()
        grid_df["min_samples_label"] = grid_df["min_samples"].fillna("default").astype(str)
        fig_grid = px.scatter(
            grid_df, x="min_cluster_size", y="coherence", color="min_samples_label",
            facet_col="n_neighbors", size="topics",
            labels={
                "min_cluster_size": "Min cluster size",
                "coherence": "NPMI coherence",
                "min_samples_label": "min_samples",
                "topics": "Topics",
                "n_neighbors": "n_neighbors",
            },
            color_discrete_sequence=MUTED_PALETTE,
        )
        st.plotly_chart(fig_grid, use_container_width=True, key=f"grid_search_{suffix}")
        best = grid_df.loc[grid_df["coherence"].idxmax()]
        st.caption(
            "Each point is one configuration; point size shows the number of topics. "
            f"Selected configuration: n_neighbors={int(best.n_neighbors)}, "
            f"min_cluster_size={int(best.min_cluster_size)}, min_samples={best.min_samples_label}, "
            f"resulting in {int(best.topics)} topics (coherence {best.coherence:.3f})."
        )

    st.divider()


with section_model:
    sub_trends, sub_explorer, sub_map = st.tabs(["3.1. Trends", "3.2. Explorer", "3.3. Map"])

    # -- Trends --------------------------------------------------------------
    with sub_trends:
        render_model_overview("trends")
        st.subheader("Trends")
        st.caption(
            "Shows how the frequency of each BERTopic-discovered topic changes over time, "
            "revealing which reputational risk themes are emerging or declining."
        )

        with st.container(border=True):
            st.markdown("#### Topics over time")
            st.caption(
                "Chunk frequency per topic, per year, across the full corpus. "
                "Source: `outputs/step3_topics_over_time.csv`."
            )

            all_topic_labels = sorted(tot_df["topic_label"].unique().tolist())
            tot_keys = [f"tot_topic_{lbl}" for lbl in all_topic_labels]

            with st.expander("Select topics to display", expanded=False):
                if st.button("Select all topics", key="tot_select_all"):
                    _set_all(tot_keys, True)
                if st.button("Clear all topics", key="tot_clear_all"):
                    _set_all(tot_keys, False)

                selected_topics = []
                for lbl, key in zip(all_topic_labels, tot_keys):
                    if st.checkbox(lbl, value=True, key=key):
                        selected_topics.append(lbl)

            time_filtered = tot_df[tot_df["topic_label"].isin(selected_topics)].copy()
            time_filtered["year"] = time_filtered["year"].astype(int)

            if not selected_topics:
                st.info("Select one or more topics above to display the chart.")
            elif time_filtered.empty:
                st.info("No data for the selected topics.")
            else:
                fig = px.line(
                    time_filtered, x="year", y="frequency", color="topic_label", markers=True,
                    color_discrete_sequence=MUTED_PALETTE,
                    labels={"frequency": "Chunk frequency", "year": "Year", "topic_label": "Topic"},
                )
                fig.update_layout(legend_title_text="Topic", hovermode="x unified")
                st.plotly_chart(fig, use_container_width=True)

    # -- Explorer --------------------------------------------------------------
    with sub_explorer:
        render_model_overview("explorer")
        st.subheader("Explorer")
        st.caption(
            "Browse the topics discovered by the model: their top-word bar charts and "
            "example text chunks assigned to each."
        )

        with st.container(border=True):
            st.markdown("#### Top words per topic")
            st.caption(
                "Bar charts of the highest-scoring keywords for each topic (c-TF-IDF weights). "
                "Generated by the BERTopic model. Source: "
                "`outputs/visualizations/topic_barcharts.html`."
            )
            if BARCHARTS_PATH.exists():
                components.html(load_barcharts(), height=650, scrolling=True)
            else:
                st.warning("Bar chart file not found. Run visualize.py to generate it.")

        with st.container(border=True):
            st.markdown("#### Sample chunks per topic")
            st.caption(
                "Select a topic to read a sample of real text chunks the model assigned to it. "
                "Source: `data/processed/step3_corpus_with_bert_topics.csv`, filtered to the selected topic."
            )

            picker_df = eval_df[["topic_id", "topic_label", "n_eval_chunks"]].copy()
            picker_df = picker_df.sort_values("n_eval_chunks", ascending=False)
            picker_df["picker_label"] = picker_df.apply(
                lambda r: f"Topic {int(r['topic_id'])}: {r['topic_label']}", axis=1
            )
            selected_picker = st.selectbox(
                "Select a topic", options=picker_df["picker_label"].tolist(), key="explorer_chunk_topic"
            )
            topic_id = int(picker_df[picker_df["picker_label"] == selected_picker].iloc[0]["topic_id"])

            topic_chunks = corpus_df[corpus_df["bertopic_id"] == topic_id]
            sample = (
                topic_chunks.sample(min(5, len(topic_chunks)), random_state=42)
                if len(topic_chunks) else topic_chunks
            )

            if sample.empty:
                st.info("No chunks for this topic.")
            else:
                st.markdown(f"**Showing 5 of {len(topic_chunks):,} chunks:**")
                for _, row in sample.iterrows():
                    label = f"{row['ticker']} · {int(row['year'])}"
                    with st.expander(label):
                        st.write(row["text"])
                        cats = ", ".join(row["matched_categories"]) if row["matched_categories"] else "—"
                        st.caption(f"Keyword categories matched: {cats}")

        with st.container(border=True):
            st.markdown("#### Topic activity heatmap")
            st.caption(
                "Chunk frequency per topic, per year, as a heatmap. Source: "
                "`outputs/step3_topics_over_time.csv`, pivoted into a topic by year matrix."
            )
            heatmap_data = tot_df.pivot_table(
                index="topic_label", columns="year", values="frequency", fill_value=0
            )
            fig_heat = px.imshow(
                heatmap_data,
                labels={"x": "Year", "y": "Topic", "color": "Chunks"},
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_heat.update_layout(height=max(500, len(heatmap_data) * 22))
            fig_heat.update_yaxes(tickmode="linear")
            st.plotly_chart(fig_heat, use_container_width=True)

    # -- Map --------------------------------------------------------------
    with sub_map:
        render_model_overview("map")
        st.subheader("Map")
        with st.container(border=True):
            st.markdown("#### Intertopic distance map")
            st.caption(
                "Each point represents one topic; topics placed closer together share more "
                "similar language. Use the dropdown inside the map to highlight a specific "
                "topic, or the reference table to look up a label by topic number. Generated "
                "by BERTopic's built-in visualization function; labels come from "
                "`outputs/step4_evaluation_results.csv`."
            )

            if not DISTANCE_MAP_PATH.exists():
                st.warning("Distance map file not found. Run visualize.py to generate it.")
            else:
                html_str = build_labeled_distance_map(load_distance_map(), eval_df)

                col_map, col_table = st.columns([3, 2])

                with col_map:
                    components.html(html_str, height=650, scrolling=True)

                with col_table:
                    st.markdown("**Topic reference**")
                    lookup_df = eval_df[["topic_id", "topic_label", "n_eval_chunks"]].sort_values("topic_id")
                    st.dataframe(
                        lookup_df.rename(columns={"topic_id": "ID", "topic_label": "Label", "n_eval_chunks": "Chunks"}),
                        use_container_width=True,
                        hide_index=True,
                        height=600,
                    )

# ══════════════════════════════════════════════════════════════════════════
# ④ EVALUATION
# ══════════════════════════════════════════════════════════════════════════
with section_eval:
    st.subheader("Model Evaluation")

    eval_set_df = load_eval_set().copy()
    # chunk_id is only unique within a filing, so a chunk is identified by company + year + id.
    chunk_key = [c for c in ("cik", "year", "chunk_id") if c in eval_set_df.columns]
    n_eval_chunks = len(eval_set_df.drop_duplicates(chunk_key)) if chunk_key else len(eval_set_df)
    n_label_pairs = len(eval_set_df)
    n_eval_unassigned = int((eval_set_df["predicted_topic_id"] == -1).sum())

    st.caption(
        "This section evaluates how well the BERTopic model's results align with "
        "reputational risk categories, comparing the model's output against a manually "
        f"labeled gold standard of {n_eval_chunks} text chunks, each manually labeled with "
        f"one of the {n_categories} keyword-dictionary categories."
    )

    with methodology_section("evaluation", "Methodology: Evaluation design"):
        st.markdown(
            f"- **Gold standard.** {n_eval_chunks} chunks were drawn at random, stratified by "
            "primary keyword category and by chunk length (three length bands), so that every "
            "category and both short and long chunks are represented. Each chunk was labeled "
            f"manually with one or more of the {n_categories} dictionary categories, which gives "
            f"{n_label_pairs} chunk-label pairs in total.\n"
            f"- **Why BERTScore.** The model's {n_model_topics} topics and the {n_categories} "
            "dictionary categories are independent taxonomies without a one-to-one mapping, so "
            "accuracy-style label matching is not possible. BERTScore (Zhang et al., 2020) "
            "compares meaning instead: it measures the semantic similarity between a topic's top "
            "keywords and the keyword list of the manually assigned category.\n"
            "- **Interpretation.** A high F1 means the vocabulary the model learned for a topic "
            "closely matches the vocabulary of the category humans assigned to the same text. "
            "Topics without any manually labeled chunk receive no score.\n"
            f"- **Coverage limit.** {n_eval_unassigned} of the {n_label_pairs} pairs fall into "
            "the unassigned group, because the model placed those chunks in no topic at all. "
            "They cannot be scored against a topic and are therefore missing from the per-topic "
            "results below."
        )

    n_topics = len(eval_df)
    n_covered = int(eval_df["bertscore_f1"].notna().sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Topics evaluated", n_topics)
    k2.metric("With manual-label coverage", f"{n_covered}/{n_topics}")
    k3.metric("Mean BERTScore F1", f"{eval_df['bertscore_f1'].mean():.3f}")
    k4.metric("Hand-labeled chunks", f"{n_eval_chunks} ({n_label_pairs} labels)")

    st.divider()

    with st.container(border=True):
        st.markdown("#### Per-topic metrics")
        st.caption(
            "Computed in `src/step4_evaluate.py` using the `bert-score` library (Zhang et al., 2020), "
            "comparing each topic's keywords against its matched manual label's keyword "
            "dictionary text. Topics without manually labeled chunks show no BERTScore, a "
            "gap in evaluation-set coverage, not an error."
        )

        eval_display = eval_df[["topic_label", "bertscore_f1", "n_eval_chunks"]].copy()
        try:
            styled = (
                eval_display.style
                .background_gradient(subset=["bertscore_f1"], cmap="Blues")
                .format({"bertscore_f1": "{:.4f}"})
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)
        except Exception:
            st.dataframe(
                eval_display.round(4), use_container_width=True, hide_index=True
            )

    with st.container(border=True):
        st.markdown("#### Manual label vs. model topic")
        st.caption(
            "Compares, chunk by chunk, the category a human assigned against the topic the "
            f"model predicted. Two different taxonomies ({n_model_topics} model topics vs. "
            f"{n_categories} manual categories), so this shows alignment patterns rather than "
            "exact matches. Source: `outputs/step4_evaluation_set.csv` joined with "
            "`outputs/step4_evaluation_results.csv`."
        )

        eval_set_df["model_topic_label"] = eval_set_df["predicted_topic_id"].map(id_to_label)
        eval_set_df.loc[eval_set_df["predicted_topic_id"] == -1, "model_topic_label"] = "Unassigned"
        eval_set_df["model_topic_label"] = eval_set_df["model_topic_label"].fillna("Unassigned")

        cross = pd.crosstab(eval_set_df["manual_label"], eval_set_df["model_topic_label"])
        if cross.empty:
            st.info("No labeled chunks available to compare.")
        else:
            fig_cross = px.imshow(
                cross,
                labels={"x": "Model topic", "y": "Manual label", "color": "Chunks"},
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_cross.update_layout(height=max(550, len(cross) * 45))
            fig_cross.update_yaxes(tickmode="linear")
            st.plotly_chart(fig_cross, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# REFERENCES (below the tabs, visible from every section)
# ══════════════════════════════════════════════════════════════════════════
with methodology_section("references", "References"):
    st.markdown(
        "- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF "
        "procedure. *arXiv:2203.05794.* https://arxiv.org/abs/2203.05794\n"
        "- Hanay, U., İnce, H., & Işık, G. (2024). Identifying Key Factors of Reputational Risk "
        "in Finance Sector Using a Linguistic Fuzzy Modeling Approach. *Systems, 12*(10), 440. "
        "https://doi.org/10.3390/systems12100440\n"
        "- Perera, S., Jin, X., Maurushat, A., & Opoku, D.-G. J. (2022). Factors Affecting "
        "Reputational Damage to Organisations Due to Cyberattacks. *Informatics, 9*(1), 28. "
        "https://doi.org/10.3390/informatics9010028\n"
        "- Rajagopal, V., Shanmugam, P. V., & Nandre, R. (2022). Quantifying reputation risk "
        "using a fuzzy cognitive map: A case of a pharmaceutical supply chain. *Journal of "
        "Advances in Management Research, 19*(1), 78–105. "
        "https://doi.org/10.1108/JAMR-08-2020-0203\n"
        "- Tonello, M. (2007). *Reputation Risk: A Corporate Governance Perspective* "
        "(Research Report R-1412-07-WG). The Conference Board.\n"
        "- Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: "
        "Evaluating Text Generation with BERT. *arXiv:1904.09675.* "
        "https://arxiv.org/abs/1904.09675\n"
        "- Zhu, X., Wang, Y., & Li, J. (2022). What drives reputational risk? Evidence from "
        "textual risk disclosures in financial statements. *Humanities and Social Sciences "
        "Communications, 9*(1). https://doi.org/10.1057/s41599-022-01341-y"
    )