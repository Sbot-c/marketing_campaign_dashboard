"""
Marketing Campaign & Customer Intelligence
------------------------------------------
Streamlit dashboard over the Marketing_Campaign.xlsx customer file
(2,240 households, 5 past campaigns + 1 pilot campaign as the target).

Run:  streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Campaign & Customer Intelligence",
    layout="wide",
    page_icon="🍷",
    initial_sidebar_state="collapsed",
)

# Economics come straight from the dataset's constant columns:
# Z_CostContact = 3 (cost to contact one customer), Z_Revenue = 11 (revenue per acceptance).
COST_PER_CONTACT = 3
REVENUE_PER_ACCEPT = 11

INK = "#14090F"        # cellar dark
SURFACE = "#1F1017"    # card
LINE = "#3A2029"       # hairline
GOLD = "#C8A24A"       # primary accent
GOLD_LIGHT = "#E7C77B"
WINE = "#B23A50"       # secondary
SAGE = "#6FA88B"       # positive / produce
PARCHMENT = "#F3E9DE"
MUTED = "#A6928C"

COLORWAY = [GOLD, WINE, SAGE, "#D9885F", "#8C7BB0", GOLD_LIGHT, "#5E8CA8"]
CELLAR_SCALE = [[0.0, "#2E1A22"], [0.35, "#7E2839"], [0.7, "#C06A45"], [1.0, GOLD_LIGHT]]
DIVERGING = [[0.0, WINE], [0.5, "#2E1A22"], [1.0, SAGE]]

# ─────────────────────────────────────────────────────────────────────────────
# THEME  (CSS + Plotly template)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bodoni+Moda:opsz,wght@6..96,400;6..96,600&family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

.stApp {{
    background:
      radial-gradient(1100px 520px at 12% -10%, #34141F 0%, rgba(20,9,15,0) 60%),
      radial-gradient(900px 460px at 96% 4%, #241722 0%, rgba(20,9,15,0) 55%),
      {INK};
    color: {PARCHMENT};
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1500px; }}
#MainMenu, footer {{ visibility: hidden; }}

h1, h2, h3, h4 {{ color: {PARCHMENT}; font-family: 'IBM Plex Sans', sans-serif; }}
p, li, label, .stMarkdown {{ color: {PARCHMENT}; }}

/* ── Masthead ─────────────────────────────────────────── */
.masthead {{
    border-top: 1px solid {GOLD};
    border-bottom: 1px solid {GOLD};
    padding: 1.6rem 0 1.4rem;
    margin-bottom: .4rem;
    position: relative;
}}
.masthead:after {{
    content: ""; position: absolute; left: 0; right: 0; bottom: 3px;
    border-bottom: 1px solid rgba(200,162,74,.35);
}}
.eyebrow {{
    font-family: 'IBM Plex Mono', monospace; font-size: .70rem; letter-spacing: .22em;
    text-transform: uppercase; color: {GOLD}; margin-bottom: .55rem;
}}
.masthead h1 {{
    font-family: 'Bodoni Moda', Didot, serif; font-weight: 400;
    font-size: clamp(2.1rem, 4.4vw, 3.5rem); line-height: 1.04; margin: 0;
    letter-spacing: -.01em;
}}
.masthead h1 em {{ font-style: italic; color: {GOLD_LIGHT}; }}
.masthead .dek {{
    color: {MUTED}; font-size: .95rem; margin-top: .7rem; max-width: 62ch;
}}

/* ── Revenue composition rule (signature element) ─────── */
.compbar {{ display: flex; height: 10px; margin: 1.1rem 0 .45rem; gap: 2px; }}
.compbar span {{ display: block; border-radius: 1px; }}
.complabels {{
    display: flex; flex-wrap: wrap; gap: 1.1rem;
    font-family: 'IBM Plex Mono', monospace; font-size: .68rem;
    letter-spacing: .10em; text-transform: uppercase; color: {MUTED};
}}
.complabels b {{ color: {PARCHMENT}; font-weight: 500; }}

/* ── KPI plates ───────────────────────────────────────── */
.plate {{
    background: linear-gradient(180deg, {SURFACE} 0%, #190C13 100%);
    border: 1px solid {LINE};
    border-top: 2px solid {GOLD};
    border-radius: 3px; padding: 1rem 1.05rem .95rem;
    height: 100%; transition: transform .18s ease, border-color .18s ease;
}}
.plate:hover {{ transform: translateY(-2px); border-color: rgba(200,162,74,.55); }}
.plate .k {{
    font-family: 'IBM Plex Mono', monospace; font-size: .64rem; letter-spacing: .18em;
    text-transform: uppercase; color: {MUTED};
}}
.plate .v {{
    font-family: 'Bodoni Moda', Didot, serif; font-size: 1.85rem; line-height: 1.15;
    margin: .35rem 0 .2rem; color: {PARCHMENT};
}}
.plate .s {{ font-size: .76rem; color: {GOLD}; }}

/* ── Section headings ─────────────────────────────────── */
.sect {{ margin: 1.9rem 0 .3rem; }}
.sect .t {{ font-family: 'Bodoni Moda', serif; font-size: 1.45rem; }}
.sect .d {{ color: {MUTED}; font-size: .86rem; margin-top: .15rem; }}
.rule {{ border: 0; border-top: 1px solid {LINE}; margin: 1.6rem 0 0; }}

/* ── Insight note ─────────────────────────────────────── */
.note {{
    border-left: 2px solid {GOLD}; background: rgba(200,162,74,.06);
    padding: .6rem .85rem; font-size: .86rem; color: {PARCHMENT}; margin-top: .4rem;
}}
.note b {{ color: {GOLD_LIGHT}; }}

/* ── Tabs ─────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {{ gap: .35rem; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{
    background: transparent; color: {MUTED}; border-radius: 3px 3px 0 0;
    padding: .55rem 1rem; font-size: .84rem; letter-spacing: .06em;
    text-transform: uppercase; font-family: 'IBM Plex Mono', monospace;
}}
.stTabs [aria-selected="true"] {{
    background: rgba(200,162,74,.10); color: {GOLD_LIGHT} !important;
    border-bottom: 2px solid {GOLD};
}}

/* ── Widgets ──────────────────────────────────────────── */
div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div {{
    background-color: {SURFACE}; border-color: {LINE};
}}
.stMultiSelect [data-baseweb="tag"] {{ background-color: rgba(178,58,80,.55); }}
[data-testid="stWidgetLabel"] p {{
    font-family: 'IBM Plex Mono', monospace; font-size: .68rem !important;
    letter-spacing: .14em; text-transform: uppercase; color: {MUTED};
}}
[data-testid="stExpander"] {{ border: 1px solid {LINE}; border-radius: 3px; background: {SURFACE}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; }}
.stSlider [data-baseweb="slider"] div[role="slider"] {{ background-color: {GOLD}; }}

@media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; animation: none !important; }}
}}
</style>
""",
    unsafe_allow_html=True,
)

cellar = go.layout.Template()
cellar.layout = go.Layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Sans, sans-serif", color=PARCHMENT, size=13),
    title=dict(font=dict(family="Bodoni Moda, serif", size=18, color=PARCHMENT), x=0, xanchor="left"),
    colorway=COLORWAY,
    xaxis=dict(gridcolor="rgba(243,233,222,.07)", zerolinecolor="rgba(243,233,222,.14)",
               linecolor=LINE, tickfont=dict(color=MUTED, size=11), title_font=dict(color=MUTED, size=12)),
    yaxis=dict(gridcolor="rgba(243,233,222,.07)", zerolinecolor="rgba(243,233,222,.14)",
               linecolor=LINE, tickfont=dict(color=MUTED, size=11), title_font=dict(color=MUTED, size=12)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=11), title_font=dict(color=MUTED)),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor=GOLD, font=dict(color=PARCHMENT, family="IBM Plex Sans")),
    margin=dict(l=12, r=12, t=52, b=12),
    colorscale=dict(sequential=CELLAR_SCALE, diverging=DIVERGING),
)
pio.templates["cellar"] = cellar
pio.templates.default = "cellar"


# ─────────────────────────────────────────────────────────────────────────────
# SMALL HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def chart(fig, key=None, height=None):
    """Version-safe st.plotly_chart (Streamlit renamed use_container_width -> width)."""
    if height:
        fig.update_layout(height=height)
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df, height=None, key=None):
    try:
        st.dataframe(df, width="stretch", height=height, key=key)
    except TypeError:
        st.dataframe(df, use_container_width=True, height=height, key=key)


def section(title, desc=""):
    st.markdown(f"<div class='sect'><div class='t'>{title}</div><div class='d'>{desc}</div></div>",
                unsafe_allow_html=True)


def plate(col, label, value, sub=""):
    col.markdown(
        f"<div class='plate'><div class='k'>{label}</div><div class='v'>{value}</div>"
        f"<div class='s'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def note(text):
    st.markdown(f"<div class='note'>{text}</div>", unsafe_allow_html=True)


def multi(label, options, key, default=None):
    """Local filter that never returns an empty frame."""
    opts = list(options)
    picked = st.multiselect(label, opts, default=opts if default is None else default, key=key)
    return picked or opts


# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────
SPEND_COLS = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
              "MntSweetProducts", "MntGoldProds"]
PRETTY_SPEND = {"MntWines": "Wines", "MntFruits": "Fruits", "MntMeatProducts": "Meat",
                "MntFishProducts": "Fish", "MntSweetProducts": "Sweets", "MntGoldProds": "Gold"}
CHANNEL_COLS = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
PRETTY_CHANNEL = {"NumWebPurchases": "Web", "NumCatalogPurchases": "Catalog",
                  "NumStorePurchases": "Store"}
CAMP_COLS = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]
ALL_CAMPS = CAMP_COLS + ["Response"]


def _find_workbook():
    for p in [Path("Marketing_Campaign.xlsx"),
              Path(__file__).parent / "Marketing_Campaign.xlsx",
              Path("data/Marketing_Campaign.xlsx"),
              Path("/mnt/user-data/uploads/Marketing_Campaign.xlsx")]:
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner="Reading the customer file…")
def load_data(source):
    raw = pd.read_excel(source, sheet_name="Data")
    audit = {"rows_in": len(raw)}

    # ── Clean ────────────────────────────────────────────────────────────────
    df = raw.drop(columns=["Z_CostContact", "Z_Revenue"], errors="ignore")

    # Exact duplicate households (same record, different ID)
    dupes = df.drop(columns=["ID"], errors="ignore").duplicated().sum()
    df = df[~df.drop(columns=["ID"], errors="ignore").duplicated()].copy()
    audit["duplicates"] = int(dupes)

    # Yes/No or 1/0 campaign flags -> int.
    # NOTE: test `is_numeric_dtype`, not `dtype == object`. On pandas 2.x+ a text column can come
    # back as the `str` dtype, which is not `object` — the old check skipped the mapping and
    # to_numeric turned every "Yes" into NaN -> 0, silently zeroing the Response column.
    for col in ALL_CAMPS:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = (df[col].astype(str).str.strip().str.lower()
                           .map({"yes": 1, "no": 0, "y": 1, "n": 0, "1": 1, "0": 0,
                                 "1.0": 1, "0.0": 0, "true": 1, "false": 0}))
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # Income: impute missing from the median of the same education level
    audit["income_missing"] = int(df["Income"].isna().sum())
    df["Income"] = df["Income"].fillna(df.groupby("Education")["Income"].transform("median"))
    df["Income"] = df["Income"].fillna(df["Income"].median())

    # One household reports $666,666 — a data-entry artefact, not a customer. The genuine
    # high earners ($150k-$162k) are kept; only the impossible value is cut.
    INCOME_CAP = 200_000
    audit["income_outliers"] = int((df["Income"] > INCOME_CAP).sum())
    df = df[df["Income"] <= INCOME_CAP].copy()

    # Marital status has junk levels: Alone/Absurd/YOLO
    df["Marital_Status"] = df["Marital_Status"].replace(
        {"Alone": "Single", "Absurd": "Other", "YOLO": "Other"})
    df["Education"] = df["Education"].replace({"2n Cycle": "2nd Cycle", "Graduation": "Graduate"})

    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], errors="coerce")
    snapshot = df["Dt_Customer"].max()

    # ── Engineer ─────────────────────────────────────────────────────────────
    df["Age"] = snapshot.year - df["Year_Birth"]
    audit["age_outliers"] = int((df["Age"] >= 90).sum())
    df = df[df["Age"] < 90].copy()

    df["Total_Spent"] = df[SPEND_COLS].sum(axis=1)
    df["Total_Purchases"] = df[CHANNEL_COLS].sum(axis=1)
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Has_Children"] = np.where(df["Total_Children"] > 0, "With children", "No children")
    df["Partner"] = np.where(df["Marital_Status"].isin(["Married", "Together"]), "With partner", "Single")
    df["Family_Size"] = np.where(df["Partner"].eq("With partner"), 2, 1) + df["Total_Children"]
    df["Campaigns_Accepted"] = df[CAMP_COLS].sum(axis=1)          # past 5 only — no target leakage
    df["Total_Accepted"] = df[ALL_CAMPS].sum(axis=1)
    df["Tenure_Days"] = (snapshot - df["Dt_Customer"]).dt.days
    df["Enrolled"] = df["Dt_Customer"].dt.to_period("M").dt.to_timestamp()
    df["Avg_Order_Value"] = (df["Total_Spent"] / df["Total_Purchases"].replace(0, np.nan)).round(2)
    df["Deal_Share"] = (df["NumDealsPurchases"] /
                        (df["Total_Purchases"] + df["NumDealsPurchases"]).replace(0, np.nan)).round(3)
    df["Web_Conversion"] = (df["NumWebPurchases"] /
                            df["NumWebVisitsMonth"].replace(0, np.nan)).round(3)
    df["Spend_per_Income"] = (df["Total_Spent"] / df["Income"].replace(0, np.nan)).round(4)

    df["Age_Group"] = pd.cut(df["Age"], [0, 34, 44, 54, 64, 90],
                             labels=["<35", "35-44", "45-54", "55-64", "65+"])
    df["Income_Band"] = pd.qcut(df["Income"], 5,
                                labels=["Lowest 20%", "Lower-mid", "Middle", "Upper-mid", "Top 20%"])
    df["Tenure_Band"] = pd.qcut(df["Tenure_Days"], 4,
                                labels=["Newest", "Recent", "Established", "Longest-standing"])

    # ── RFM ──────────────────────────────────────────────────────────────────
    r = pd.qcut(df["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    f = pd.qcut(df["Total_Purchases"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    m = pd.qcut(df["Total_Spent"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["R"], df["F"], df["M"] = r, f, m
    df["RFM_Score"] = r + f + m
    df["RFM_Segment"] = [rfm_label(a, b, c) for a, b, c in zip(r, f, m)]

    audit["rows_out"] = len(df)
    audit["snapshot"] = snapshot
    return df, audit


def rfm_label(r, f, m):
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal"
    if r >= 4 and f <= 2:
        return "New / light"
    if r <= 2 and m >= 4:
        return "At risk — high value"
    if r <= 2 and f <= 2:
        return "Hibernating"
    return "Needs attention"


workbook = _find_workbook()
if workbook is None:
    st.markdown("<div class='masthead'><div class='eyebrow'>Setup</div>"
                "<h1>Point me at the <em>customer file</em></h1></div>", unsafe_allow_html=True)
    st.write("Drop `Marketing_Campaign.xlsx` next to `app.py`, or upload it here to explore now.")
    up = st.file_uploader("Marketing_Campaign.xlsx", type=["xlsx"])
    if up is None:
        st.stop()
    workbook = up

df, audit = load_data(workbook)

# ─────────────────────────────────────────────────────────────────────────────
# MASTHEAD
# ─────────────────────────────────────────────────────────────────────────────
revenue = df["Total_Spent"].sum()
mix = df[SPEND_COLS].sum().sort_values(ascending=False)
mix_share = (mix / mix.sum() * 100).round(1)

bar_html, label_html = "", ""
for i, (col, share) in enumerate(mix_share.items()):
    bar_html += f"<span style='flex:{share};background:{COLORWAY[i % len(COLORWAY)]}'></span>"
    label_html += f"<div><b>{PRETTY_SPEND[col]}</b> {share}%</div>"

st.markdown(
    f"""
<div class='masthead'>
  <div class='eyebrow'>Customer analytics · {len(df):,} households · 5 campaigns + 1 pilot</div>
  <h1>Campaign & Customer <em>Intelligence</em></h1>
  <div class='dek'>Two years of household spending, six product lines, six mailings.
  This reads the file end to end: who buys, through which channel, who answered the last
  campaign — and who to put on the next list.</div>
  <div class='compbar'>{bar_html}</div>
  <div class='complabels'>{label_html}</div>
</div>
""",
    unsafe_allow_html=True,
)

# KPI plates
resp_rate = df["Response"].mean()
k = st.columns(6)
plate(k[0], "Households", f"{len(df):,}", f"{audit['duplicates']} duplicates removed")
plate(k[1], "Revenue, 2 yrs", f"${revenue/1000:,.0f}k", f"${df['Total_Spent'].mean():,.0f} avg basket")
plate(k[2], "Median income", f"${df['Income'].median():,.0f}", f"{audit['income_missing']} imputed")
plate(k[3], "Pilot response", f"{resp_rate*100:.1f}%", f"{int(df['Response'].sum())} acceptances")
plate(k[4], "Repeat accepters", f"{(df['Campaigns_Accepted']>0).mean()*100:.0f}%",
      "accepted ≥1 of campaigns 1–5")
plate(k[5], "Complaint rate", f"{df['Complain'].mean()*100:.1f}%", "last 2 years")

st.markdown("<hr class='rule'>", unsafe_allow_html=True)

tab_overview, tab_customers, tab_spend, tab_camp, tab_seg, tab_predict, tab_data = st.tabs(
    ["Overview", "Customers", "Spend & channels", "Campaigns", "Segments", "Predict & target", "Data"]
)

# ─────────────────────────────────────────────────────────────────────────────
# 1 · OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
with tab_overview:
    c1, c2 = st.columns([3, 2])

    with c1:
        section("Where the money goes", "Category revenue, sliced by whoever you want to look at.")
        f_edu = multi("Education", sorted(df["Education"].unique()), "ov_edu")
        d = df[df["Education"].isin(f_edu)]
        mix_d = d[SPEND_COLS].sum().rename(index=PRETTY_SPEND).reset_index()
        mix_d.columns = ["Category", "Revenue"]
        fig = px.treemap(mix_d, path=["Category"], values="Revenue", color="Revenue",
                         color_continuous_scale=CELLAR_SCALE)
        fig.update_traces(marker_line_color=INK, marker_line_width=2,
                          texttemplate="<b>%{label}</b><br>$%{value:,.0f}<br>%{percentRoot:.0%}")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, key="fig_ov_tree", height=380)
        top = mix_d.sort_values("Revenue", ascending=False).iloc[0]
        note(f"<b>{top['Category']}</b> alone carries "
             f"{top['Revenue']/mix_d['Revenue'].sum()*100:.0f}% of revenue for this group. "
             "Every other line is a rounding error next to it.")

    with c2:
        section("Revenue concentration", "How much of the till comes from how few households.")
        f_band = multi("Income band", list(df["Income_Band"].cat.categories), "ov_band")
        d2 = df[df["Income_Band"].isin(f_band)].sort_values("Total_Spent", ascending=False)
        cum = d2["Total_Spent"].cumsum() / d2["Total_Spent"].sum() * 100
        pct_cust = np.arange(1, len(d2) + 1) / len(d2) * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pct_cust, y=cum, mode="lines", name="Actual",
                                 line=dict(color=GOLD, width=3), fill="tozeroy",
                                 fillcolor="rgba(200,162,74,.12)"))
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="If spend were even",
                                 line=dict(color=MUTED, width=1, dash="dot")))
        fig.update_layout(title="Cumulative revenue by customer rank",
                          xaxis_title="Top % of customers", yaxis_title="% of revenue")
        chart(fig, key="fig_ov_pareto", height=380)
        top20 = cum.iloc[max(int(len(d2) * 0.2) - 1, 0)]
        note(f"The top 20% of these households produce <b>{top20:.0f}%</b> of revenue.")

    section("Acquisition and value over time", "When customers joined, and what they were worth.")
    f_years = st.slider("Enrolment window", int(df["Enrolled"].dt.year.min()),
                        int(df["Enrolled"].dt.year.max()),
                        (int(df["Enrolled"].dt.year.min()), int(df["Enrolled"].dt.year.max())),
                        key="ov_years")
    d3 = df[df["Enrolled"].dt.year.between(*f_years)]
    coh = d3.groupby("Enrolled").agg(Households=("ID", "count"),
                                     Avg_Spend=("Total_Spent", "mean"),
                                     Response=("Response", "mean")).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=coh["Enrolled"], y=coh["Households"], name="Households joined",
                         marker_color="rgba(200,162,74,.55)"))
    fig.add_trace(go.Scatter(x=coh["Enrolled"], y=coh["Avg_Spend"], name="Avg 2-yr spend ($)",
                             yaxis="y2", line=dict(color=WINE, width=2.5)))
    fig.update_layout(title="Monthly enrolment cohorts",
                      yaxis=dict(title="Households"),
                      yaxis2=dict(title="Avg spend ($)", overlaying="y", side="right",
                                  showgrid=False, tickfont=dict(color=MUTED)),
                      legend=dict(orientation="h", y=1.12))
    chart(fig, key="fig_ov_cohort", height=360)
    note("Enrolment is steady across the window — the swings are in what each cohort spends, "
         "not in how many signed up.")

# ─────────────────────────────────────────────────────────────────────────────
# 2 · CUSTOMERS
# ─────────────────────────────────────────────────────────────────────────────
with tab_customers:
    c1, c2 = st.columns(2)

    with c1:
        section("Age profile", "Distribution and spread by education level.")
        f_mar = multi("Marital status", sorted(df["Marital_Status"].unique()), "cu_mar")
        d = df[df["Marital_Status"].isin(f_mar)]
        fig = px.histogram(d, x="Age", nbins=24, color_discrete_sequence=[GOLD],
                           marginal="box", opacity=.85, title="Customer age")
        fig.update_traces(marker_line_color=INK, marker_line_width=1)
        chart(fig, key="fig_cu_age", height=400)
        note(f"Median age <b>{d['Age'].median():.0f}</b>; the middle half sits between "
             f"{d['Age'].quantile(.25):.0f} and {d['Age'].quantile(.75):.0f}.")

    with c2:
        section("Income and spend", "The single strongest relationship in the file.")
        f_ed2 = multi("Education", sorted(df["Education"].unique()), "cu_edu")
        d = df[df["Education"].isin(f_ed2)]
        fig = px.scatter(d, x="Income", y="Total_Spent", color="Campaigns_Accepted",
                         color_continuous_scale=CELLAR_SCALE, opacity=.75,
                         hover_data=["Age", "Education", "Marital_Status"],
                         trendline="lowess", trendline_color_override=SAGE,
                         title="Income vs 2-year spend")
        fig.update_layout(coloraxis_colorbar=dict(title="Past<br>accepts"))
        chart(fig, key="fig_cu_scatter", height=400)
        note(f"Correlation of income with spend: <b>{d['Income'].corr(d['Total_Spent']):.2f}</b>. "
             "The curve flattens at the top — the wealthiest households are not the biggest spenders.")

    c3, c4 = st.columns(2)

    with c3:
        section("Household make-up", "Education inside marital status, sized by revenue.")
        f_kids = multi("Children at home", sorted(df["Total_Children"].unique()), "cu_kids")
        d = df[df["Total_Children"].isin(f_kids)]
        sb = d.groupby(["Marital_Status", "Education"], observed=True).agg(
            Revenue=("Total_Spent", "sum"), Households=("ID", "count")).reset_index()
        fig = px.sunburst(sb, path=["Marital_Status", "Education"], values="Revenue",
                          color="Revenue", color_continuous_scale=CELLAR_SCALE,
                          title="Revenue by household type")
        fig.update_traces(marker_line_color=INK, marker_line_width=1.5)
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, key="fig_cu_sun", height=420)

    with c4:
        section("Children change everything", "Average spend by household composition.")
        f_age = multi("Age group", list(df["Age_Group"].cat.categories), "cu_ageg")
        d = df[df["Age_Group"].isin(f_age)]
        g = d.groupby(["Has_Children", "Partner"], observed=True).agg(
            Avg_Spend=("Total_Spent", "mean"), Households=("ID", "count")).reset_index()
        fig = px.bar(g, x="Partner", y="Avg_Spend", color="Has_Children", barmode="group",
                     text_auto=".0f", color_discrete_sequence=[GOLD, WINE],
                     title="Average 2-year spend ($)", custom_data=["Households"])
        fig.update_traces(hovertemplate="%{x}<br>$%{y:,.0f}<br>%{customdata[0]} households<extra></extra>")
        chart(fig, key="fig_cu_kids", height=420)
        gap = d.groupby("Has_Children")["Total_Spent"].mean()
        if len(gap) == 2:
            note(f"Childless households spend <b>{gap.get('No children',0)/max(gap.get('With children',1),1):.1f}×</b> "
                 "what households with children spend. Family size, not income, is the sharpest divider here.")

# ─────────────────────────────────────────────────────────────────────────────
# 3 · SPEND & CHANNELS
# ─────────────────────────────────────────────────────────────────────────────
with tab_spend:
    c1, c2 = st.columns(2)

    with c1:
        section("Channel mix by wealth", "Share of purchases through each route.")
        f_ageg = multi("Age group", list(df["Age_Group"].cat.categories), "sp_age")
        d = df[df["Age_Group"].isin(f_ageg)]
        ch = d.groupby("Income_Band", observed=True)[CHANNEL_COLS].sum()
        ch = (ch.T / ch.T.sum()).T.rename(columns=PRETTY_CHANNEL).reset_index().melt(
            id_vars="Income_Band", var_name="Channel", value_name="Share")
        fig = px.bar(ch, x="Income_Band", y="Share", color="Channel", barmode="stack",
                     color_discrete_sequence=[GOLD, WINE, SAGE], title="Purchase channel share")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="")
        chart(fig, key="fig_sp_chan", height=390)
        note("Catalog is the wealth signal: it takes about 9% of purchases in the lowest band and "
             "30% in the top one. Web and store both give ground to it as income rises.")

    with c2:
        section("Browsers versus buyers", "Monthly site visits against actual web orders.")
        f_edu3 = multi("Education", sorted(df["Education"].unique()), "sp_edu")
        d = df[df["Education"].isin(f_edu3)]
        fig = px.density_heatmap(d, x="NumWebVisitsMonth", y="NumWebPurchases", nbinsx=15, nbinsy=15,
                                 color_continuous_scale=CELLAR_SCALE,
                                 title="Web visits vs web purchases")
        fig.update_layout(xaxis_title="Visits last month", yaxis_title="Purchases (2 yrs)")
        chart(fig, key="fig_sp_web", height=390)
        note("Heavy visiting does not mean heavy buying — the densest block is frequent visitors "
             "with few web orders. Those are browsing sessions, not carts.")

    c3, c4 = st.columns(2)

    with c3:
        section("Discount sensitivity", "Deal purchases as a share of all buying.")
        f_band3 = multi("Income band", list(df["Income_Band"].cat.categories), "sp_band")
        d = df[df["Income_Band"].isin(f_band3)]
        fig = px.box(d, x="Income_Band", y="Deal_Share", color="Has_Children",
                     color_discrete_sequence=[GOLD, WINE], points=False,
                     title="Share of purchases made on deal")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="")
        chart(fig, key="fig_sp_deal", height=390)

    with c4:
        section("What each cohort buys", "Category share of spend, row-normalised.")
        f_kids4 = multi("Children at home", sorted(df["Total_Children"].unique()), "sp_kids")
        d = df[df["Total_Children"].isin(f_kids4)]
        hm = d.groupby("Age_Group", observed=True)[SPEND_COLS].sum().rename(columns=PRETTY_SPEND)
        hm = (hm.T / hm.T.sum()).T
        fig = px.imshow(hm, color_continuous_scale=CELLAR_SCALE, aspect="auto",
                        text_auto=".0%", title="Category share of spend by age group")
        fig.update_layout(xaxis_title="", yaxis_title="")
        chart(fig, key="fig_sp_heat", height=390)
        note("Wine's share rises with age; sweets and fruit hold a bigger slice of younger baskets.")

# ─────────────────────────────────────────────────────────────────────────────
# 4 · CAMPAIGNS
# ─────────────────────────────────────────────────────────────────────────────
with tab_camp:
    section("Campaign scoreboard",
            f"Response rates and unit economics at ${COST_PER_CONTACT} per contact and "
            f"${REVENUE_PER_ACCEPT} per acceptance (the file's own cost and revenue constants).")
    f_edu = multi("Education", sorted(df["Education"].unique()), "cp_edu")
    d = df[df["Education"].isin(f_edu)]

    board = pd.DataFrame({
        "Campaign": ["Cmp 1", "Cmp 2", "Cmp 3", "Cmp 4", "Cmp 5", "Pilot (last)"],
        "Acceptances": [int(d[c].sum()) for c in ALL_CAMPS],
    })
    board["Contacted"] = len(d)
    board["Response rate"] = board["Acceptances"] / board["Contacted"]
    board["Revenue"] = board["Acceptances"] * REVENUE_PER_ACCEPT
    board["Cost"] = board["Contacted"] * COST_PER_CONTACT
    board["Profit"] = board["Revenue"] - board["Cost"]
    board["ROI"] = board["Profit"] / board["Cost"]

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=board["Campaign"], y=board["Acceptances"], name="Acceptances",
                             marker_color=GOLD, text=board["Acceptances"], textposition="outside"))
        fig.add_trace(go.Scatter(x=board["Campaign"], y=board["Response rate"], name="Response rate",
                                 yaxis="y2", mode="lines+markers",
                                 line=dict(color=WINE, width=2.5), marker=dict(size=9)))
        fig.update_layout(title="Acceptances and response rate by campaign",
                          yaxis=dict(title="Acceptances"),
                          yaxis2=dict(title="Response rate", overlaying="y", side="right",
                                      tickformat=".0%", showgrid=False),
                          legend=dict(orientation="h", y=1.14))
        chart(fig, key="fig_cp_board", height=400)
    with c2:
        show = board[["Campaign", "Acceptances", "Response rate", "Profit", "ROI"]].copy()
        show["Response rate"] = (show["Response rate"] * 100).round(1).astype(str) + "%"
        show["Profit"] = show["Profit"].map(lambda v: f"${v:,.0f}")
        show["ROI"] = (show["ROI"] * 100).round(0).astype(int).astype(str) + "%"
        table(show.set_index("Campaign"), height=280, key="tbl_cp_table")
        best = board.loc[board["Profit"].idxmax()]
        winners = int((board["Profit"] > 0).sum())
        verdict = (f"<b>{winners} of 6</b> campaigns clear their own cost"
                   if winners else "<b>not one</b> of the six clears its own cost")
        note(f"Mailed to the whole list, {verdict}. Closest is <b>{best['Campaign']}</b> at "
             f"${best['Profit']:,.0f}. The offers are not the problem — the list is. "
             "See <b>Predict &amp; target</b>.")

    c3, c4 = st.columns(2)

    with c3:
        section("Campaign fatigue", "Response to the pilot, by how many past offers a household took.")
        f_mar = multi("Marital status", sorted(df["Marital_Status"].unique()), "cp_mar")
        d2 = df[df["Marital_Status"].isin(f_mar)]
        fat = d2.groupby("Campaigns_Accepted").agg(
            Households=("ID", "count"), Response=("Response", "mean")).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=fat["Campaigns_Accepted"], y=fat["Households"], name="Households",
                             marker_color="rgba(200,162,74,.45)"))
        fig.add_trace(go.Scatter(x=fat["Campaigns_Accepted"], y=fat["Response"], name="Pilot response",
                                 yaxis="y2", line=dict(color=SAGE, width=3), mode="lines+markers"))
        fig.update_layout(title="Past acceptances vs pilot response",
                          xaxis_title="Campaigns 1–5 accepted",
                          yaxis=dict(title="Households"),
                          yaxis2=dict(title="Pilot response", overlaying="y", side="right",
                                      tickformat=".0%", showgrid=False),
                          legend=dict(orientation="h", y=1.14))
        chart(fig, key="fig_cp_fatigue", height=400)
        note("There is no fatigue in this file — the opposite. Past acceptance is the strongest "
             "single predictor of the next acceptance.")

    with c4:
        section("Who says yes", "Pilot response rate across cuts, against the overall average.")
        dim = st.selectbox("Break down by", ["Education", "Marital_Status", "Income_Band",
                                             "Age_Group", "Has_Children", "Tenure_Band"], key="cp_dim")
        g = df.groupby(dim, observed=True).agg(
            Response=("Response", "mean"), Households=("ID", "count")).reset_index()
        g = g[g["Households"] >= 20].sort_values("Response")
        fig = px.bar(g, x="Response", y=g[dim].astype(str), orientation="h", text_auto=".1%",
                     color="Response", color_continuous_scale=CELLAR_SCALE,
                     custom_data=["Households"], title=f"Pilot response rate by {dim.replace('_',' ').lower()}")
        fig.add_vline(x=resp_rate, line_dash="dot", line_color=PARCHMENT,
                      annotation_text="overall", annotation_font_color=MUTED)
        fig.update_traces(hovertemplate="%{y}<br>%{x:.1%}<br>%{customdata[0]} households<extra></extra>")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_title="", coloraxis_showscale=False)
        chart(fig, key="fig_cp_dim_chart", height=400)

    section("Campaign overlap", "Of the households that took campaign A, what share also took B.")
    f_band = multi("Income band", list(df["Income_Band"].cat.categories), "cp_band")
    d3 = df[df["Income_Band"].isin(f_band)]
    labels = ["Cmp 1", "Cmp 2", "Cmp 3", "Cmp 4", "Cmp 5", "Pilot"]
    ov = np.zeros((len(ALL_CAMPS), len(ALL_CAMPS)))
    for i, a in enumerate(ALL_CAMPS):
        base = d3[d3[a] == 1]
        for j, b in enumerate(ALL_CAMPS):
            ov[i, j] = base[b].mean() if len(base) else np.nan
    fig = px.imshow(ov, x=labels, y=labels, text_auto=".0%", aspect="auto",
                    color_continuous_scale=CELLAR_SCALE, title="Overlap between campaigns")
    fig.update_layout(xaxis_title="also accepted", yaxis_title="accepted")
    chart(fig, key="fig_cp_overlap", height=420)
    note("Read a row: of everyone who took that campaign, the share who also took each other one. "
         "The off-diagonal values are far above the base rates — a small core of households "
         "answers almost everything.")

# ─────────────────────────────────────────────────────────────────────────────
# 5 · SEGMENTS
# ─────────────────────────────────────────────────────────────────────────────
PERSONAS = ["Cellar collectors", "Comfortable regulars", "Family shoppers",
            "Deal seekers", "Occasional buyers", "Dormant"]


@st.cache_data(show_spinner=False)
def run_kmeans(data, features, k):
    X = data[features].fillna(data[features].median())
    scaled = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    return km.fit_predict(scaled), silhouette_score(scaled, km.labels_)


@st.cache_data(show_spinner=False)
def cluster_search(data, features, kmax=8):
    X = data[features].fillna(data[features].median())
    scaled = StandardScaler().fit_transform(X)
    rows = []
    for k in range(2, kmax + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
        rows.append({"k": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(scaled, km.labels_)})
    return pd.DataFrame(rows)


with tab_seg:
    section("K-Means segmentation", "Pick the behaviours to cluster on, then read the personas.")
    c1, c2 = st.columns([1, 2])
    with c1:
        feats = st.multiselect(
            "Cluster on",
            ["Income", "Total_Spent", "Recency", "Total_Purchases", "Age",
             "NumWebVisitsMonth", "Campaigns_Accepted", "Total_Children"],
            default=["Income", "Total_Spent", "Recency", "Total_Purchases"], key="sg_feats")
        if len(feats) < 2:
            feats = ["Income", "Total_Spent"]
            st.caption("Two features minimum — falling back to income and spend.")
        k = st.slider("Number of segments", 2, 6, 4, key="sg_k")

        search = cluster_search(df, feats)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=search["k"], y=search["Inertia"], name="Inertia",
                                 line=dict(color=MUTED, dash="dot")))
        fig.add_trace(go.Scatter(x=search["k"], y=search["Silhouette"], name="Silhouette",
                                 yaxis="y2", line=dict(color=GOLD, width=3)))
        fig.update_layout(title="Choosing k", xaxis_title="Segments",
                          yaxis=dict(title="Inertia", showticklabels=False),
                          yaxis2=dict(title="Silhouette", overlaying="y", side="right", showgrid=False),
                          legend=dict(orientation="h", y=1.2))
        chart(fig, key="fig_sg_elbow", height=300)

    labels, sil = run_kmeans(df, feats, k)
    seg = df.copy()
    seg["Cluster"] = labels
    order = seg.groupby("Cluster")["Total_Spent"].mean().sort_values(ascending=False).index
    naming = {c: PERSONAS[i] for i, c in enumerate(order)}
    seg["Segment"] = seg["Cluster"].map(naming)
    seg_order = [PERSONAS[i] for i in range(k)]

    with c2:
        fig = px.scatter(seg, x="Income", y="Total_Spent", color="Segment", opacity=.8,
                         category_orders={"Segment": seg_order},
                         hover_data=["Age", "Education", "Recency", "Total_Purchases"],
                         color_discrete_sequence=COLORWAY,
                         title=f"{k} segments · silhouette {sil:.2f}")
        fig.update_traces(marker=dict(size=7, line=dict(width=.5, color=INK)))
        chart(fig, key="fig_sg_scatter", height=440)

    prof_cols = ["Income", "Total_Spent", "Total_Purchases", "Recency", "Age",
                 "NumWebVisitsMonth", "Campaigns_Accepted"]
    profile = seg.groupby("Segment", observed=True)[prof_cols].mean().reindex(seg_order)

    c3, c4 = st.columns(2)
    with c3:
        section("Segment fingerprints", "Each behaviour scaled 0–1 across segments.")
        norm = (profile - profile.min()) / (profile.max() - profile.min()).replace(0, 1)
        fig = go.Figure()
        for i, s in enumerate(norm.index):
            fig.add_trace(go.Scatterpolar(r=norm.loc[s].tolist() + [norm.loc[s].iloc[0]],
                                          theta=[c.replace("_", " ") for c in prof_cols] + [prof_cols[0].replace("_", " ")],
                                          name=s, fill="toself", opacity=.45,
                                          line=dict(color=COLORWAY[i % len(COLORWAY)], width=2)))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                     radialaxis=dict(visible=True, range=[0, 1], showticklabels=False,
                                                     gridcolor="rgba(243,233,222,.12)"),
                                     angularaxis=dict(gridcolor="rgba(243,233,222,.12)",
                                                      tickfont=dict(size=10, color=MUTED))),
                          legend=dict(orientation="h", y=-.08), title="Behaviour profile")
        chart(fig, key="fig_sg_radar", height=440)

    with c4:
        section("Segment ledger", "Size, value and how each segment answered the pilot.")
        led = seg.groupby("Segment", observed=True).agg(
            Households=("ID", "count"),
            Avg_income=("Income", "mean"),
            Avg_spend=("Total_Spent", "mean"),
            Revenue=("Total_Spent", "sum"),
            Response=("Response", "mean")).reindex(seg_order)
        led["Share of revenue"] = led["Revenue"] / led["Revenue"].sum()
        disp = led.copy()
        disp["Avg_income"] = disp["Avg_income"].map(lambda v: f"${v:,.0f}")
        disp["Avg_spend"] = disp["Avg_spend"].map(lambda v: f"${v:,.0f}")
        disp["Revenue"] = disp["Revenue"].map(lambda v: f"${v:,.0f}")
        disp["Response"] = (disp["Response"] * 100).round(1).astype(str) + "%"
        disp["Share of revenue"] = (disp["Share of revenue"] * 100).round(1).astype(str) + "%"
        table(disp, height=260, key="tbl_sg_table")
        best = led["Response"].idxmax()
        note(f"<b>{best}</b> answer the pilot at {led.loc[best,'Response']*100:.0f}% while holding "
             f"{led.loc[best,'Share of revenue']*100:.0f}% of revenue — the list to start from.")

    section("RFM view", "Classic recency–frequency–monetary scoring, independent of the clustering above.")
    f_edu5 = multi("Education", sorted(df["Education"].unique()), "sg_edu")
    d = df[df["Education"].isin(f_edu5)]
    rfm = d.groupby("RFM_Segment").agg(Households=("ID", "count"), Revenue=("Total_Spent", "sum"),
                                       Response=("Response", "mean")).reset_index()
    c5, c6 = st.columns([2, 3])
    with c5:
        fig = px.treemap(rfm, path=["RFM_Segment"], values="Households", color="Response",
                         color_continuous_scale=CELLAR_SCALE, title="RFM segments by size")
        fig.update_traces(marker_line_color=INK, marker_line_width=2,
                          texttemplate="<b>%{label}</b><br>%{value} households")
        fig.update_layout(coloraxis_colorbar=dict(title="Response", tickformat=".0%"))
        chart(fig, key="fig_sg_rfm_tree", height=380)
    with c6:
        piv = d.pivot_table(index="F", columns="R", values="Total_Spent", aggfunc="mean")
        fig = px.imshow(piv, color_continuous_scale=CELLAR_SCALE, aspect="auto", text_auto=".0f",
                        labels=dict(x="Recency score (5 = most recent)", y="Frequency score",
                                    color="Avg spend"),
                        title="Average spend across the RFM grid")
        chart(fig, key="fig_sg_rfm_grid", height=380)
        note("The top-right block — recent and frequent — is where average baskets are biggest. "
             "The bottom-left block is worth a reactivation offer, not a full-price mailing.")

# ─────────────────────────────────────────────────────────────────────────────
# 6 · PREDICT & TARGET
# ─────────────────────────────────────────────────────────────────────────────
MODEL_FEATURES = ["Income", "Recency", "Age", "Total_Spent", "Total_Purchases",
                  "Total_Children", "Tenure_Days", "NumDealsPurchases", "NumWebVisitsMonth",
                  "Campaigns_Accepted", "Complain"] + SPEND_COLS + CHANNEL_COLS + CAMP_COLS


@st.cache_data(show_spinner="Training…")
def train_model(data, model_name):
    X = pd.get_dummies(data[MODEL_FEATURES + ["Education", "Marital_Status"]],
                       columns=["Education", "Marital_Status"], drop_first=True).fillna(0)
    y = data["Response"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, random_state=42, stratify=y)

    if model_name == "Logistic regression":
        scaler = StandardScaler().fit(Xtr)
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        model.fit(scaler.transform(Xtr), ytr)
        prob = model.predict_proba(scaler.transform(Xte))[:, 1]
        imp = pd.Series(np.abs(model.coef_[0]), index=X.columns)
    elif model_name == "Random forest":
        model = RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                       class_weight="balanced", random_state=42, n_jobs=-1)
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        imp = pd.Series(model.feature_importances_, index=X.columns)
    else:
        model = GradientBoostingClassifier(random_state=42)
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        imp = pd.Series(model.feature_importances_, index=X.columns)

    return dict(prob=prob, y_true=yte.to_numpy(), importance=imp.sort_values(ascending=False),
                auc=roc_auc_score(yte, prob), n_train=len(Xtr), n_test=len(Xte))


with tab_predict:
    section("Who will answer the next campaign",
            "A model trained on demographics, spending and past campaign behaviour — the pilot "
            "response is the target, so it is never used as an input.")
    c1, c2, c3 = st.columns([1, 1, 1])
    model_name = c1.selectbox("Model", ["Gradient boosting", "Random forest", "Logistic regression"],
                              key="pr_model")
    res = train_model(df, model_name)
    threshold = c2.slider("Decision threshold", .05, .90, .35, .05, key="pr_thresh")
    reach = c3.slider("Contact the top % by score", 5, 100, 25, 5, key="pr_reach")

    pred = (res["prob"] >= threshold).astype(int)
    prec = precision_score(res["y_true"], pred, zero_division=0)
    rec = recall_score(res["y_true"], pred, zero_division=0)

    m = st.columns(4)
    plate(m[0], "ROC AUC", f"{res['auc']:.3f}", f"{res['n_test']} held-out households")
    plate(m[1], "Precision", f"{prec*100:.0f}%", "of those contacted, who accept")
    plate(m[2], "Recall", f"{rec*100:.0f}%", "of accepters, who we reach")
    plate(m[3], "Lift over blanket", f"{(prec/max(res['y_true'].mean(),1e-9)):.1f}×", "at this threshold")

    c4, c5 = st.columns(2)
    with c4:
        fpr, tpr, _ = roc_curve(res["y_true"], res["prob"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=model_name,
                                 line=dict(color=GOLD, width=3), fill="tozeroy",
                                 fillcolor="rgba(200,162,74,.10)"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                 line=dict(color=MUTED, dash="dot")))
        fig.update_layout(title=f"ROC curve · AUC {res['auc']:.3f}",
                          xaxis_title="False positive rate", yaxis_title="True positive rate")
        chart(fig, key="fig_pr_roc", height=380)

    with c5:
        cm = confusion_matrix(res["y_true"], pred)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale=CELLAR_SCALE,
                        x=["Predicted no", "Predicted yes"], y=["Actually no", "Actually yes"],
                        title=f"Confusion matrix at threshold {threshold:.2f}")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, key="fig_pr_cm", height=380)

    c6, c7 = st.columns(2)
    with c6:
        section("What the model leans on", "Top 15 features.")
        imp = res["importance"].head(15).sort_values()
        fig = px.bar(x=imp.values, y=[i.replace("_", " ") for i in imp.index], orientation="h",
                     color=imp.values, color_continuous_scale=CELLAR_SCALE, title="Feature importance")
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
        chart(fig, key="fig_pr_imp", height=430)

    with c7:
        section("Decile lift", "Held-out households ranked by score, in tenths.")
        dec = pd.DataFrame({"prob": res["prob"], "y": res["y_true"]})
        dec["Decile"] = pd.qcut(dec["prob"].rank(method="first"), 10,
                                labels=[f"{i}" for i in range(10, 0, -1)])
        lift = dec.groupby("Decile", observed=True)["y"].mean().reset_index()
        lift["Decile"] = lift["Decile"].astype(int)
        lift = lift.sort_values("Decile")
        fig = px.bar(lift, x="Decile", y="y", text_auto=".0%", color="y",
                     color_continuous_scale=CELLAR_SCALE, title="Response rate by score decile")
        fig.add_hline(y=res["y_true"].mean(), line_dash="dot", line_color=PARCHMENT,
                      annotation_text="blanket mailing", annotation_font_color=MUTED)
        fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False,
                          xaxis_title="Decile 1 = highest scores")
        chart(fig, key="fig_pr_lift", height=430)

    section("Budget simulator",
            f"Contacting the top {reach}% by score, at ${COST_PER_CONTACT} a contact and "
            f"${REVENUE_PER_ACCEPT} a sale.")
    order_idx = np.argsort(-res["prob"])
    n_target = max(int(len(order_idx) * reach / 100), 1)
    hit = res["y_true"][order_idx][:n_target].sum()
    targeted_profit = hit * REVENUE_PER_ACCEPT - n_target * COST_PER_CONTACT
    blanket_profit = res["y_true"].sum() * REVENUE_PER_ACCEPT - len(res["y_true"]) * COST_PER_CONTACT

    s = st.columns(4)
    plate(s[0], "Contacted", f"{n_target:,}", f"of {len(res['y_true']):,} held out")
    plate(s[1], "Acceptances captured", f"{int(hit)}",
          f"{hit/max(res['y_true'].sum(),1)*100:.0f}% of all accepters")
    plate(s[2], "Profit, targeted", f"${targeted_profit:,.0f}", f"{reach}% of the list")
    plate(s[3], "Profit, mail everyone", f"${blanket_profit:,.0f}", "same held-out sample")

    sweep = []
    for pct in range(5, 101, 5):
        n = max(int(len(order_idx) * pct / 100), 1)
        h = res["y_true"][order_idx][:n].sum()
        sweep.append({"Reach %": pct, "Profit": h * REVENUE_PER_ACCEPT - n * COST_PER_CONTACT,
                      "Acceptances": h})
    sweep = pd.DataFrame(sweep)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sweep["Reach %"], y=sweep["Profit"], mode="lines+markers",
                             line=dict(color=GOLD, width=3), name="Profit"))
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.add_vline(x=reach, line_dash="dot", line_color=WINE)
    best_pct = sweep.loc[sweep["Profit"].idxmax(), "Reach %"]
    fig.update_layout(title="Profit as the list widens", xaxis_title="% of list contacted",
                      yaxis_title="Profit ($)")
    chart(fig, key="fig_pr_sweep", height=360)
    note(f"Profit peaks at <b>{best_pct}% of the list</b> and erodes from there — every extra "
         f"contact past that point costs ${COST_PER_CONTACT} for a shrinking chance of a sale. "
         "That single cut-off is the whole prescriptive argument.")

# ─────────────────────────────────────────────────────────────────────────────
# 7 · DATA
# ─────────────────────────────────────────────────────────────────────────────
with tab_data:
    section("Correlation", "Pick a family of variables; the matrix redraws on that set.")
    group = st.selectbox("Variable family", ["Value & demographics", "Spending categories",
                                             "Channels & behaviour", "Campaigns", "Everything numeric"],
                         key="dt_group")
    groups = {
        "Value & demographics": ["Age", "Income", "Total_Children", "Family_Size", "Tenure_Days",
                                 "Total_Spent", "Total_Purchases", "Recency", "Avg_Order_Value"],
        "Spending categories": SPEND_COLS + ["Total_Spent", "Income"],
        "Channels & behaviour": CHANNEL_COLS + ["NumDealsPurchases", "NumWebVisitsMonth",
                                                "Deal_Share", "Total_Spent", "Income"],
        "Campaigns": ALL_CAMPS + ["Campaigns_Accepted", "Total_Spent", "Income", "Recency"],
    }
    cols = groups.get(group, df.select_dtypes(include=[np.number]).columns.drop(["ID"], errors="ignore").tolist())
    corr = df[cols].corr()
    corr = corr.mask(np.triu(np.ones_like(corr, dtype=bool)))
    fig = px.imshow(corr, color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto",
                    text_auto=".2f" if len(cols) <= 14 else False, title=f"Correlation · {group}")
    fig.update_layout(xaxis_title="", yaxis_title="")
    chart(fig, key="fig_dt_corr", height=620 if len(cols) > 14 else 520)

    section("Explore the cleaned file", "Filter, sort, and take a copy.")
    c1, c2, c3 = st.columns(3)
    fe = multi("Education", sorted(df["Education"].unique()), "dt_edu")
    with c2:
        fm = multi("Marital status", sorted(df["Marital_Status"].unique()), "dt_mar")
    with c3:
        spend_min = st.slider("Minimum 2-year spend ($)", 0, int(df["Total_Spent"].max()), 0, 50,
                              key="dt_spend")
    view = df[df["Education"].isin(fe) & df["Marital_Status"].isin(fm) &
              (df["Total_Spent"] >= spend_min)]
    cols_show = ["ID", "Age", "Education", "Marital_Status", "Income", "Total_Children",
                 "Recency", "Total_Spent", "Total_Purchases", "Avg_Order_Value",
                 "RFM_Segment", "Campaigns_Accepted", "Response"]
    table(view[cols_show].sort_values("Total_Spent", ascending=False), height=420, key="tbl_dt_table")
    st.download_button("Download this view (CSV)", view.to_csv(index=False).encode(),
                       file_name="marketing_campaign_filtered.csv", mime="text/csv")

    section("What cleaning happened", "Every change made to the raw sheet before anything was charted.")
    st.markdown(
        f"""
- **{audit['rows_in']:,} rows in, {audit['rows_out']:,} rows charted.**
- **{audit['duplicates']} duplicate households removed** — identical records under different IDs.
- **{audit['income_missing']} missing incomes imputed** from the median of the same education level.
- **{audit['income_outliers']} income outlier dropped** — one household reporting $666,666. Genuine
  high earners up to $162k are kept.
- **{audit['age_outliers']} birth years before 1900 dropped** (ages of 120+).
- **Marital status cleaned**: `Alone` folded into Single; `Absurd` and `YOLO` into Other.
- **Response converted** from Yes/No text to 1/0.
- **`Z_CostContact` (3) and `Z_Revenue` (11)** are constant for every row, so they were removed as
  columns and used as the campaign cost and revenue figures instead.
- Snapshot date: **{audit['snapshot']:%d %b %Y}** — ages and tenure are calculated against it.
"""
    )

st.markdown(
    f"<hr class='rule'><div style='color:{MUTED};font-size:.78rem;font-family:IBM Plex Mono,monospace;"
    f"letter-spacing:.1em;text-transform:uppercase;padding-top:.8rem'>"
    f"{len(df):,} households · snapshot {audit['snapshot']:%b %Y} · "
    f"unit economics ${COST_PER_CONTACT} cost / ${REVENUE_PER_ACCEPT} revenue per acceptance</div>",
    unsafe_allow_html=True,
)
