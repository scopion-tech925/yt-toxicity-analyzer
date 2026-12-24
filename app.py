"""YouTube Toxicity Analyzer - Streamlit dashboard.

Reads data/youtube_toxicity.db through eda.py and scores free text with toxicity.py,
so no other project file needs to change. Charts use Altair (bundled with Streamlit).
"""
from __future__ import annotations

import html
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import config
import eda
import toxicity

st.set_page_config(page_title="YouTube Toxicity Analyzer", page_icon="🎭", layout="wide")

GOLD, TEAL, CORAL, VIOLET, SKY, MINT, PINK = (
    "#f2c14e", "#2ec4b6", "#ff6b6b", "#9b5de5", "#4cc9f0", "#80ed99", "#f15bb5")
PALETTE = [GOLD, TEAL, CORAL, VIOLET, SKY, MINT, PINK]
INK, MUTED, NAVY, GRID = "#f4efe6", "#a9b4c2", "#0d1b2a", "rgba(244,239,230,0.13)"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');
:root{--ink:#f4efe6;--muted:#a9b4c2;--gold:#f2c14e;--teal:#2ec4b6;--coral:#ff6b6b;--violet:#9b5de5;--sky:#4cc9f0;
--line:rgba(242,193,78,.30);--panel:rgba(22,40,62,.85)}
html,body,.stApp{background:
 radial-gradient(1100px 620px at 0% -10%,rgba(155,93,229,.30),transparent 60%),
 radial-gradient(900px 620px at 100% 0%,rgba(46,196,182,.22),transparent 60%),
 radial-gradient(800px 600px at 50% 110%,rgba(255,107,107,.14),transparent 60%),
 linear-gradient(180deg,#0d1b2a,#13263c 60%,#0d1b2a)!important;color:var(--ink);font-family:'Inter',sans-serif}
[data-testid="stHeader"]{background:transparent}#MainMenu,footer{visibility:hidden}
.block-container{max-width:1240px;padding-top:1.4rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#10243a,#0d1b2a)!important;border-right:1px solid var(--line)}
.side-title{font-family:'Playfair Display',serif;font-size:1.4rem;color:var(--gold);margin-bottom:.2rem}
.side-rule{height:2px;background:linear-gradient(90deg,var(--gold),var(--coral),var(--violet));border-radius:2px;margin:.2rem 0 1rem}

/* hero */
.hero{position:relative;padding:2rem 2.2rem;border-radius:22px;background:var(--panel);
 border:1px solid var(--line);box-shadow:0 0 0 5px rgba(242,193,78,.06),0 18px 40px rgba(0,0,0,.32);overflow:hidden}
.hero:before{content:"";position:absolute;inset:0;border-radius:22px;padding:1.5px;
 background:linear-gradient(120deg,var(--gold),var(--coral),var(--violet),var(--sky),var(--teal));
 -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask-composite:exclude;pointer-events:none}
.eyebrow{display:inline-block;font-size:.72rem;font-weight:700;letter-spacing:.22em;text-transform:uppercase;color:var(--gold);
 border-top:1px solid var(--gold);border-bottom:1px solid var(--gold);padding:.25rem .2rem}
.hero h1{font-family:'Playfair Display',serif;font-weight:800;font-size:clamp(2.1rem,4.4vw,3.4rem);line-height:1.08;margin:.8rem 0 .5rem;
 background:linear-gradient(90deg,#f2c14e,#ff6b6b 35%,#9b5de5 65%,#4cc9f0);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{max-width:66ch;margin:0;color:var(--muted);line-height:1.65}

/* metric cards */
.metric{padding:1.05rem 1.2rem;min-height:118px;border-radius:18px;color:#10202e;box-shadow:0 12px 26px rgba(0,0,0,.28);border:1px solid rgba(255,255,255,.25)}
.metric.gold{background:linear-gradient(135deg,#ffe29a,#f2b134)}
.metric.teal{background:linear-gradient(135deg,#8ff3e6,#21b3a4)}
.metric.coral{background:linear-gradient(135deg,#ffb3b3,#ff6b6b)}
.metric.violet{background:linear-gradient(135deg,#d5b8ff,#9b5de5)}
.metric-label{font-size:.7rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;opacity:.8}
.metric-value{font-family:'Playfair Display',serif;font-size:2.2rem;font-weight:800;line-height:1.1;margin-top:.3rem}
.metric-note{font-size:.78rem;opacity:.8;margin-top:.15rem}

/* section headings + panels */
.section{display:flex;align-items:center;gap:1rem;margin:1.7rem 0 .7rem}
.section h2{font-family:'Playfair Display',serif;font-size:1.55rem;margin:0;color:var(--ink)}
.section .orn{color:var(--gold);font-size:1.1rem}
.section .rule{flex:1;height:1px;background:linear-gradient(90deg,var(--gold),transparent)}
.note{color:var(--muted);font-size:.9rem;margin:-.2rem 0 .8rem}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:1rem 1.3rem;box-shadow:0 12px 28px rgba(0,0,0,.22)}
.insight{border-left:4px solid var(--gold);padding:.9rem 1.2rem;background:rgba(242,193,78,.08);border-radius:0 14px 14px 0;
 margin:.3rem 0 .6rem;color:var(--ink);line-height:1.6}
.insight b{color:var(--gold)}
.stat{padding:1rem 1.2rem;border-radius:16px;background:rgba(255,255,255,.04);border:1px solid var(--line)}
.stat small{color:var(--muted)}.stat b{display:block;font-family:'Playfair Display',serif;font-size:1.8rem;color:var(--gold)}
.stat.alt b{color:var(--teal)}

/* comment cards */
.comment{display:grid;grid-template-columns:6px minmax(0,1fr) auto;gap:.9rem;align-items:center;margin-bottom:.65rem;
 padding:.85rem 1rem;border-radius:14px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.09)}
.stripe{align-self:stretch;min-height:38px;border-radius:99px;background:var(--sev)}
.comment-text{line-height:1.5;overflow-wrap:anywhere}
.chip{display:inline-block;margin-top:.35rem;padding:.12rem .6rem;border-radius:99px;font-size:.72rem;font-weight:600;
 color:#10202e;background:var(--sky)}
.badge{padding:.3rem .75rem;border-radius:99px;background:var(--sev);color:#1d1216;font-weight:800;font-size:.85rem}
.sev-high{--sev:var(--coral)}.sev-mid{--sev:var(--gold)}.sev-low{--sev:var(--teal)}

/* try-it meter */
.meter{height:16px;border-radius:99px;background:rgba(255,255,255,.1);overflow:hidden;margin:.6rem 0 .3rem}
.meter-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--teal),var(--gold),var(--coral))}
.verdict{font-family:'Playfair Display',serif;font-size:1.7rem;font-weight:700}
.cat{display:inline-block;margin:.25rem .3rem 0 0;padding:.25rem .75rem;border-radius:99px;font-size:.8rem;font-weight:600;
 color:#10202e;background:var(--violet)}

/* html tables */
.tbl-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:14px}
table.tbl{width:100%;border-collapse:collapse;font-size:.9rem}
table.tbl th{background:rgba(242,193,78,.14);color:var(--gold);text-align:left;font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;padding:.7rem .9rem}
table.tbl td{padding:.6rem .9rem;border-top:1px solid rgba(255,255,255,.07);color:var(--ink)}
table.tbl tr:nth-child(even) td{background:rgba(255,255,255,.025)}
.empty{padding:1.4rem;border:1px dashed var(--line);border-radius:16px;color:var(--muted);text-align:center}
.footer{margin-top:2.6rem;text-align:center;color:var(--muted);font-size:.8rem;letter-spacing:.08em}

/* tabs */
button[data-baseweb="tab"]{color:var(--muted)!important;font-weight:600;font-size:1rem}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--gold)!important}
div[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--gold),var(--coral))!important;height:3px}
div[data-baseweb="tab-border"]{background:var(--line)!important}

/* widgets stay readable whatever Streamlit theme the visitor has */
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label,[data-testid="stWidgetLabel"] span{color:#f4efe6!important;font-weight:600}
[data-testid="stCaptionContainer"] p,[data-testid="stCaptionContainer"] span{color:#a9b4c2!important}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,input,textarea{background:#14283f!important;color:#f4efe6!important;
 border:1px solid rgba(242,193,78,.35)!important;border-radius:12px!important}
div[data-baseweb="select"] *{color:#f4efe6!important}
div[data-baseweb="select"] svg{fill:#f2c14e!important}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] li{background:#14283f!important;color:#f4efe6!important}
div[data-baseweb="popover"] li:hover{background:#26466b!important}
input::placeholder,textarea::placeholder{color:#8ea0b4!important}
[data-baseweb="tag"]{background:#9b5de5!important}[data-baseweb="tag"] *{color:#fff!important}
[data-testid="stSlider"] *{color:#f4efe6!important}
[data-testid="stSlider"] [role="slider"]{background:#f2c14e!important}
[data-testid="stDownloadButton"] button,.stButton button{background:linear-gradient(135deg,#f2c14e,#ff8a5c)!important;color:#1c1408!important;
 border:0;border-radius:12px;font-weight:700;padding:.5rem 1.2rem}
[data-testid="stDownloadButton"] button *,.stButton button *{color:#1c1408!important}
@media(max-width:760px){.comment{grid-template-columns:6px minmax(0,1fr)}.badge{grid-column:2;justify-self:start}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------- helpers -----------------------------
def section(title: str, note: str = "", ornament: str = "✦") -> None:
    st.markdown(
        f'<div class="section"><span class="orn">{ornament}</span><h2>{html.escape(title)}</h2>'
        f'<div class="rule"></div></div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="note">{html.escape(note)}</div>', unsafe_allow_html=True)


def empty(msg: str) -> None:
    st.markdown(f'<div class="empty">{msg}</div>', unsafe_allow_html=True)


def show(chart: alt.Chart | alt.LayerChart, height: int = 340) -> None:
    chart = (chart.properties(height=height, background="transparent")
             .configure_view(strokeWidth=0)
             .configure_axis(labelColor=INK, titleColor=INK, gridColor=GRID, domainColor=GRID,
                             tickColor=GRID, labelFontSize=12, titleFontSize=12)
             .configure_legend(labelColor=INK, titleColor=INK, labelFontSize=12, symbolSize=140))
    try:
        st.altair_chart(chart, theme=None, width="stretch")
    except TypeError:                                   # older Streamlit versions
        st.altair_chart(chart, theme=None, use_container_width=True)


def html_table(d: pd.DataFrame) -> str:
    return '<div class="tbl-wrap">' + d.to_html(index=False, border=0, classes="tbl", escape=True, na_rep="") + "</div>"


def strength(rho: float) -> str:
    a = abs(rho)
    word = "very weak" if a < .1 else "weak" if a < .3 else "moderate" if a < .5 else "strong"
    return f"{word} {'negative' if rho < 0 else 'positive'}"


def comment_cards(d: pd.DataFrame) -> str:
    out = []
    for _, r in d.iterrows():
        s = float(r["toxicity_score"])
        sev = "high" if s >= 0.7 else "mid" if s >= 0.4 else "low"
        text = html.escape(str(r["text_clean"])[:500])
        out.append(
            f'<div class="comment sev-{sev}"><div class="stripe"></div>'
            f'<div><div class="comment-text">{text}</div><span class="chip">{html.escape(str(r["channel"]))}</span></div>'
            f'<div class="badge">{s:.2f}</div></div>')
    return "".join(out)


@st.cache_data(show_spinner=False)
def load_data(stamp: float) -> pd.DataFrame:
    d = eda.load_frames()
    d["toxicity_score"] = pd.to_numeric(d["toxicity_score"], errors="coerce").fillna(0.0)
    d["is_toxic"] = pd.to_numeric(d["is_toxic"], errors="coerce").fillna(0).astype(int)
    d["channel"] = d["channel"].fillna("Unknown")
    d["topic"] = d["topic"].fillna("other")
    d["text_clean"] = d["text_clean"].fillna("").astype(str)
    return d


# ----------------------------- header -----------------------------
st.markdown(
    """<div class="hero"><span class="eyebrow">Comment analysis &nbsp;·&nbsp; YouTube</span>
    <h1>Reading the room,<br>one comment at a time.</h1>
    <p>Explore how toxic the conversation is across channels, topics and video reach.
    Scores are automated estimates of comment language, not judgments about the people who wrote them.</p></div>""",
    unsafe_allow_html=True)
st.write("")

# ----------------------------- data -----------------------------
if not os.path.exists(config.DB_PATH):
    empty(f"No database found at <code>{html.escape(config.DB_PATH)}</code>. Run <code>python main.py</code> first.")
    st.stop()
try:
    data = load_data(os.path.getmtime(config.DB_PATH))
except Exception as exc:  # noqa: BLE001 - show a friendly message instead of a stack trace
    empty(f"Could not read the database: {html.escape(str(exc))}")
    st.stop()

all_channels = sorted(data["channel"].unique())
chan_scale = alt.Scale(domain=all_channels, range=[PALETTE[i % len(PALETTE)] for i in range(len(all_channels))])

with st.sidebar:
    st.markdown('<div class="side-title">Filters</div><div class="side-rule"></div>', unsafe_allow_html=True)
    chosen = st.multiselect("Channels", all_channels, default=all_channels)
    st.caption("Filters apply to every tab.")

df = data[data["channel"].isin(chosen)]
if df.empty:
    empty("Select at least one channel in the sidebar.")
    st.stop()

total = len(df)
toxic_n = int(df["is_toxic"].sum())
rate = toxic_n / total
cards = (
    ("gold", "Comments analyzed", f"{total:,}", f"across {df['video_id'].nunique():,} videos"),
    ("coral", "Flagged toxic", f"{toxic_n:,}", f"{rate:.2%} of comments"),
    ("teal", "Average score", f"{df['toxicity_score'].mean():.3f}", "scale from 0 to 1"),
    ("violet", "Channels", f"{df['channel'].nunique()}", "currently selected"),
)
for col, (cls, label, value, note) in zip(st.columns(4), cards):
    col.markdown(f'<div class="metric {cls}"><div class="metric-label">{label}</div>'
                 f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                 unsafe_allow_html=True)

ch = eda.by_channel(df).reset_index()
ch["rate_pct"] = ch["toxicity_rate"] * 100
top_ch = ch.sort_values("toxicity_rate", ascending=False).iloc[0]
st.markdown(
    f'<div class="insight">Highest share of flagged comments: <b>{html.escape(str(top_ch["channel"]))}</b> '
    f'at <b>{top_ch["toxicity_rate"]:.2%}</b> ({int(top_ch["toxic"]):,} of {int(top_ch["comments"]):,} comments). '
    f'Small counts make channel-to-channel differences easy to overstate, so check the sample sizes.</div>',
    unsafe_allow_html=True)

tab_over, tab_reach, tab_explore, tab_try, tab_data = st.tabs(
    ["Overview", "Reach vs. toxicity", "Comment explorer", "Try it yourself", "Data"])

# ----------------------------- overview -----------------------------
with tab_over:
    left, right = st.columns([3, 2])
    with left:
        section("Toxicity by channel", "Share of each channel's comments flagged as toxic.")
        xmax = max(float(ch["rate_pct"].max()) * 1.25, 0.05)
        bars = alt.Chart(ch).mark_bar(cornerRadiusEnd=8, size=28).encode(
            y=alt.Y("channel:N", sort="-x", title=None),
            x=alt.X("rate_pct:Q", title="Toxic comments (%)", scale=alt.Scale(domain=[0, xmax])),
            color=alt.Color("channel:N", scale=chan_scale, legend=None),
            tooltip=[alt.Tooltip("channel:N"), alt.Tooltip("rate_pct:Q", title="Toxic %", format=".3f"),
                     alt.Tooltip("comments:Q", title="Comments", format=","), alt.Tooltip("toxic:Q", title="Toxic", format=",")])
        labels = alt.Chart(ch).mark_text(align="left", dx=8, color=INK, fontSize=13, fontWeight="bold").encode(
            y=alt.Y("channel:N", sort="-x"), x="rate_pct:Q", text=alt.Text("rate_pct:Q", format=".2f"))
        show(bars + labels, height=max(220, 56 * len(ch) + 40))
    with right:
        section("Score distribution", "How comments split by toxicity score.", "❖")
        thr = float(config.TOXIC_THRESHOLD)
        s = df["toxicity_score"]
        sev = pd.DataFrame({"level": ["Clean (score 0)", "Mild signals", "Flagged toxic"],
                            "count": [int((s <= 0).sum()), int(((s > 0) & (s < thr)).sum()), int((s >= thr).sum())]})
        sev["share"] = sev["count"] / max(sev["count"].sum(), 1)
        donut = alt.Chart(sev).mark_arc(innerRadius=62, outerRadius=118, stroke=NAVY, strokeWidth=3).encode(
            theta=alt.Theta("count:Q"),
            color=alt.Color("level:N", scale=alt.Scale(domain=list(sev["level"]), range=[TEAL, GOLD, CORAL]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("level:N", title="Level"), alt.Tooltip("count:Q", title="Comments", format=","),
                     alt.Tooltip("share:Q", title="Share", format=".2%")])
        show(donut, height=300)

    section("Toxicity by topic", "Topics are guessed from video titles; only topics with at least 5 comments are shown.", "❦")
    tp = eda.by_topic(df).reset_index().head(10)
    if tp.empty:
        empty("Not enough comments per topic for this selection.")
    else:
        tp["rate_pct"] = tp["toxicity_rate"] * 100
        tmax = max(float(tp["rate_pct"].max()) * 1.25, 0.05)
        tbars = alt.Chart(tp).mark_bar(cornerRadiusEnd=8, size=24).encode(
            y=alt.Y("topic:N", sort="-x", title=None),
            x=alt.X("rate_pct:Q", title="Toxic comments (%)", scale=alt.Scale(domain=[0, tmax])),
            color=alt.Color("rate_pct:Q", scale=alt.Scale(range=[TEAL, GOLD, CORAL]), legend=None),
            tooltip=[alt.Tooltip("topic:N"), alt.Tooltip("rate_pct:Q", title="Toxic %", format=".3f"),
                     alt.Tooltip("comments:Q", title="Comments", format=",")])
        tlabels = alt.Chart(tp).mark_text(align="left", dx=8, color=INK, fontSize=12).encode(
            y=alt.Y("topic:N", sort="-x"), x="rate_pct:Q", text=alt.Text("rate_pct:Q", format=".2f"))
        show(tbars + tlabels, height=max(220, 42 * len(tp) + 40))

    cats = [c for c in df.columns if c.startswith("cat_")]
    if cats:
        section("Types of language detected", "Share of comments with a category signal of at least 0.3.", "✧")
        cat_df = pd.DataFrame({"category": [c[4:].title() for c in cats],
                               "share": [float((df[c] >= 0.3).mean() * 100) for c in cats]})
        cbars = alt.Chart(cat_df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=54).encode(
            x=alt.X("category:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="Comments (%)"),
            color=alt.Color("category:N", scale=alt.Scale(range=PALETTE), legend=None),
            tooltip=[alt.Tooltip("category:N"), alt.Tooltip("share:Q", title="Share %", format=".3f")])
        show(cbars, height=280)

# ----------------------------- reach -----------------------------
with tab_reach:
    section("Do bigger videos attract more toxicity?", "Spearman rank correlation between log views and toxicity.")
    try:
        res, pv = eda.toxicity_vs_views(df)
    except Exception:  # noqa: BLE001 - too little data for this selection
        res, pv = {}, pd.DataFrame()

    items = [("video_level", "Video level", "videos", "n_videos", ""),
             ("comment_level", "Comment level", "comments", "n_comments", " alt")]
    shown = [(k, lab, unit, nk, cls) for k, lab, unit, nk, cls in items if k in res]
    if shown:
        for col, (k, lab, unit, nk, cls) in zip(st.columns(len(shown)), shown):
            r = res[k]
            p = r["p_value"]
            p_txt = "p &lt; 0.0001" if p < 0.0001 else f"p = {p:.4f}"
            col.markdown(f'<div class="stat{cls}"><small>{lab}</small><b>ρ = {r["spearman_rho"]:.3f}</b>'
                         f'<small>{strength(r["spearman_rho"])} · {p_txt} · n = {int(r[nk]):,} {unit}</small></div>',
                         unsafe_allow_html=True)
        st.markdown('<div class="note" style="margin-top:.8rem">Comments on the same video share one view count, so the '
                    'comment-level p-value is optimistic; rely on the video-level result.</div>', unsafe_allow_html=True)
    else:
        empty("Not enough videos with 10 or more comments to compute a correlation.")

    if not pv.empty and len(pv) >= 2:
        pv = pv.copy()
        pv["log_views"] = np.log1p(pv["view_count"])
        pv["toxicity_pct"] = pv["toxicity_rate"] * 100
        tips = [alt.Tooltip("channel:N"), alt.Tooltip("view_count:Q", title="Views", format=","),
                alt.Tooltip("toxicity_pct:Q", title="Toxic %", format=".2f"), alt.Tooltip("n_comments:Q", title="Comments")]
        if "video_title" in pv.columns:
            tips.insert(0, alt.Tooltip("video_title:N", title="Video"))
        pts = alt.Chart(pv).mark_circle(size=170, opacity=0.85, stroke=NAVY, strokeWidth=1.5).encode(
            x=alt.X("log_views:Q", title="log(1 + video views)", scale=alt.Scale(zero=False)),
            y=alt.Y("toxicity_pct:Q", title="Toxic comments (%)"),
            color=alt.Color("channel:N", scale=chan_scale, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=tips)
        layers = pts
        if pv["log_views"].nunique() > 1:
            trend = alt.Chart(pv).transform_regression("log_views", "toxicity_pct").mark_line(
                color=GOLD, strokeDash=[7, 5], size=2.6).encode(x="log_views:Q", y="toxicity_pct:Q")
            layers = pts + trend
        show(layers, height=470)
        st.caption("Each dot is one video with at least 10 comments. The dashed gold line is a simple linear trend.")

# ----------------------------- explorer -----------------------------
with tab_explore:
    section("Explore the highest-scoring comments", ornament="❀")
    a, b, c = st.columns([2, 1, 1])
    query = a.text_input("Search comment text", placeholder="Enter a word or phrase")
    min_score = b.slider("Minimum score", 0.0, 1.0, 0.0, 0.05)
    n_show = c.selectbox("Results", [10, 15, 25, 50], index=1)
    f = df
    if query:
        f = f[f["text_clean"].str.contains(query, case=False, na=False, regex=False)]
    f = f[f["toxicity_score"] >= min_score].nlargest(n_show, "toxicity_score")
    if f.empty:
        empty("No comments match these filters.")
    else:
        st.markdown(comment_cards(f), unsafe_allow_html=True)
        st.download_button("Download these comments (CSV)", f[["channel", "text_clean", "toxicity_score"]].to_csv(index=False).encode("utf-8"),
                           "filtered_comments.csv", "text/csv")

# ----------------------------- try it -----------------------------
with tab_try:
    section("Try it yourself", "Type any comment and see how the scoring model rates it.", "✎")
    txt = st.text_area("Your comment", height=130, placeholder="Type or paste a comment here")
    if st.button("Analyze comment"):
        if not txt.strip():
            empty("Enter a comment first.")
        else:
            r = toxicity.predict(txt)
            score = float(r["toxicity"])
            verdict, colour = ("Likely toxic", CORAL) if r["is_toxic"] else ("Not flagged", TEAL)
            chips = "".join(f'<span class="cat">{html.escape(str(k).title())}: {float(v):.2f}</span>'
                            for k, v in r["categories"].items() if float(v) > 0)
            if not chips:
                chips = '<span style="color:var(--muted)">No category signals detected.</span>'
            st.markdown(
                f'<div class="panel"><div class="verdict" style="color:{colour}">{verdict}</div>'
                f'<div class="meter"><div class="meter-fill" style="width:{min(max(score, 0.0), 1.0) * 100:.0f}%"></div></div>'
                f'<div style="color:var(--muted)">Toxicity score <b style="color:var(--ink)">{score:.2f}</b> '
                f'(flagged at {config.TOXIC_THRESHOLD:.2f} or above)</div>'
                f'<div style="margin-top:.6rem">{chips}</div></div>',
                unsafe_allow_html=True)

# ----------------------------- data -----------------------------
with tab_data:
    section("Summary tables", ornament="❖")
    st.markdown("**By channel**")
    ch_show = ch[["channel", "comments", "toxic", "toxicity_rate", "mean_toxicity", "median_views"]].copy()
    st.markdown(html_table(ch_show.assign(
        toxicity_rate=(ch_show["toxicity_rate"] * 100).map("{:.2f}%".format),
        median_views=ch_show["median_views"].map("{:,.0f}".format),
        comments=ch_show["comments"].map("{:,}".format))), unsafe_allow_html=True)
    st.download_button("Download channel table (CSV)", ch_show.to_csv(index=False).encode("utf-8"), "by_channel.csv", "text/csv")
    st.write("")
    st.markdown("**By topic**")
    tp_all = eda.by_topic(df).reset_index()
    if tp_all.empty:
        empty("No topics with enough comments.")
    else:
        st.markdown(html_table(tp_all.assign(toxicity_rate=(tp_all["toxicity_rate"] * 100).map("{:.2f}%".format))),
                    unsafe_allow_html=True)
        st.download_button("Download topic table (CSV)", tp_all.to_csv(index=False).encode("utf-8"), "by_topic.csv", "text/csv")

st.markdown('<div class="footer">YOUTUBE TOXICITY ANALYZER &nbsp;·&nbsp; BUILT WITH PYTHON &amp; STREAMLIT</div>',
            unsafe_allow_html=True)