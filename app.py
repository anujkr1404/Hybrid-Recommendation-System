"""Professional Streamlit interface for the Video Games hybrid recommender."""
from pathlib import Path
from html import escape
import json
import pandas as pd
import altair as alt
import streamlit as st
from recsys.recommender import Recommender,METHODS
from recsys.dataset_ui import setup_dataset
from recsys.existing_datasets import available,load_prepared

ROOT=Path(__file__).resolve().parent
ARTIFACTS=ROOT/"artifacts"
st.set_page_config(page_title="Hybrid Recommendation System",page_icon="◈",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
:root{--ink:#172540;--muted:#65748c;--accent:#2858ce;--line:#dfe5ee;--surface:#fff;--page:#f4f6fa}
[data-testid="stAppViewContainer"]{background:var(--page)}
[data-testid="stHeader"]{background:transparent;height:2rem}
[data-testid="stAppDeployButton"]{display:none}
[data-testid="stVerticalBlock"]{gap:.55rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.65rem}
[data-testid="stMarkdownContainer"] hr{margin:.3rem 0}
[data-testid="stSidebar"] hr{margin:.45rem 0}
[data-testid="stMainBlockContainer"],.block-container{padding:2.8rem 1.6rem 1.6rem;max-width:1600px}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line);min-width:265px}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:.45rem}
[data-testid="stSidebar"] h2{font-size:1rem;margin:0}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid var(--line)!important;border-radius:12px!important;box-shadow:0 2px 4px #182b4810}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:12px;padding:9px 14px;min-height:68px}
[data-testid="stMetricLabel"]{color:var(--muted);font-weight:500}
[data-testid="stMetricValue"]{font-size:1.48rem;font-weight:650;letter-spacing:-.04em;color:var(--ink)}
[data-testid="stTabs"] [role="tablist"]{gap:1.1rem;border-bottom:1px solid var(--line)}
[data-testid="stTabs"] [role="tab"]{font-size:.92rem;font-weight:600;padding:7px 8px}
[data-testid="stButton"] button{font-weight:600;border-radius:7px;min-height:30px;font-size:.82rem}
[data-testid="stButton"] button[kind="secondary"]{background:white;border-color:#cfdaed;color:#2858ce}
[data-testid="stButton"] button[kind="secondary"]:hover{background:#edf3ff;border-color:#6288e4}
h1,h2,h3{letter-spacing:-.025em}
h2{font-size:1.42rem!important}
h3{font-size:1.2rem!important}
.app-header{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:4px}
.brand-group{display:flex;gap:12px;align-items:center}
.brand-mark{width:37px;height:37px;background:#2858ce;color:#fff;border-radius:11px;display:grid;place-items:center;font-size:23px;font-weight:750;box-shadow:0 3px 9px #2858ce30}
.brand-kicker{font-weight:650;font-size:10px;letter-spacing:.13em;text-transform:uppercase;color:#64748b;margin-bottom:3px}
.brand-title{font-size:23px;line-height:1.15;font-weight:720;color:#172540;letter-spacing:-.045em;margin:0}
.brand-subtitle{font-size:12px;color:#64748b;margin-top:4px}
.status-chip{display:flex;gap:6px;align-items:center;white-space:nowrap;color:#147258;background:#e7f5ef;border:1px solid #c6e8d7;font-size:11px;font-weight:650;padding:6px 10px;border-radius:5px}
.status-dot{width:7px;height:7px;background:#17a673;border-radius:99px}
.sidebar-brand{font-size:10px;font-weight:750;letter-spacing:.13em;text-transform:uppercase;color:#6a7890;margin-bottom:7px}
.sidebar-title{font-size:19px;font-weight:720;color:#172540;letter-spacing:-.04em}
.side-info{background:#eef3ff;border:1px solid #d9e4ff;border-radius:8px;color:#456078;padding:11px;font-size:12px;line-height:1.45}
.section-kicker{font-size:10px;font-weight:700;color:#65748c;letter-spacing:.12em;text-transform:uppercase;margin:2px 0 4px}
.product-card{color:var(--ink);min-width:0}
.image-stage{height:116px;border-radius:8px;background:#f1f4f8;display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden;margin-bottom:7px}
.image-stage img{width:100%;height:100%;object-fit:contain;mix-blend-mode:multiply;padding:7px;display:block}
.rank-tag{position:absolute;z-index:1;top:8px;left:8px;border-radius:5px;padding:4px 7px;background:#fff;color:#46546c;font-size:10px;font-weight:700;box-shadow:0 1px 3px #1425411a}
.placeholder-art{font-size:26px;color:#8697aa}
.category-tag{font-size:10px;line-height:17px;color:#596d87;text-transform:uppercase;font-weight:700;letter-spacing:.05em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.product-name{font-size:13px;font-weight:680;line-height:1.38;min-height:30px;max-height:36px;margin:3px 0 4px;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;word-break:break-word}
.match-reason{font-size:11px;line-height:1.4;color:#60718a;min-height:28px;max-height:28px;overflow:hidden;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2}
.score-row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:4px;font-size:10px;color:#61718a}
.score-row strong{font-size:12px;font-weight:650;color:#172540}
.score-track{height:4px;background:#e5ebf5;border-radius:5px;margin:5px 0 2px;overflow:hidden}
.score-fill{height:100%;background:#5a80d6;border-radius:5px}
@media(max-width:900px){.app-header{align-items:flex-start}.brand-title{font-size:21px}.brand-subtitle{font-size:11px}.status-chip{display:none}.image-stage{height:115px}}
</style>
""",unsafe_allow_html=True)

@st.cache_resource
def load():
    return (Recommender.load(ARTIFACTS),
            pd.DataFrame(json.loads((ARTIFACTS/"catalog.json").read_text())),
            json.loads((ARTIFACTS/"profiles.json").read_text()),
            json.loads((ARTIFACTS/"metrics.json").read_text()))

def card_html(row,rank,reason,score):
    title=escape(str(row.title))
    category=str(row.category or "Catalog item").split(" / ")[-1]
    category=escape(category if category!="nan" else "Video Games")
    image=row.get("image")
    img=(f'<img src="{escape(image,quote=True)}" alt="{title}" loading="lazy">' if isinstance(image,str) and image.startswith("https://") else '<span class="placeholder-art">◈</span>')
    strength=max(0,min(100,float(score)*100))
    return f"""<div class="product-card"><div class="image-stage"><span class="rank-tag">#{rank:02d}</span>{img}</div>
<div class="category-tag" title="{category}">{category}</div>
<div class="product-name" title="{title}">{title}</div>
<div class="match-reason">{escape(reason)}</div>
<div class="score-row"><span>Ranking score</span><strong>{score:.3f}</strong></div>
<div class="score-track"><div class="score-fill" style="width:{strength:.1f}%"></div></div></div>"""

@st.cache_resource(show_spinner="Preparing the selected recommendation models…")
def load_existing(key):
    return load_prepared(key)

with st.sidebar:
    st.markdown('<div class="section-kicker">Data source</div>',unsafe_allow_html=True)
    source=st.radio("Choose dataset",["Use existing dataset","Custom dataset"],label_visibility="collapsed")
    if source=="Use existing dataset":
        records=available()
        names={r["id"]:r["name"] for r in records}
        existing_key=st.selectbox("Select existing dataset",list(names),format_func=names.get) if names else None
    else: existing_key=None
upload_mode=source=="Custom dataset"
custom=upload_mode or existing_key!="video-games"
if not upload_mode and existing_key is None:
    st.info("No existing datasets found. Run python -m scripts.setup_datasets --datasets all, or choose Custom dataset.")
    st.stop()
subtitle=("Upload and train on your own catalog" if upload_mode else escape(names[existing_key]) if custom else "Video games &amp; gaming products · Amazon Reviews 2023")
st.markdown(f"""<div class="app-header"><div class="brand-group"><div class="brand-mark">◈</div>
<div><div class="brand-kicker">Recommendation intelligence</div><div class="brand-title">Hybrid Recommendation System</div>
<div class="brand-subtitle">{subtitle}</div></div></div>
<div class="status-chip"><span class="status-dot"></span>Local recommendation engine</div></div>""",unsafe_allow_html=True)
if upload_mode:
    bundle=setup_dataset()
    if bundle is None: st.stop()
    model,catalog,profiles,metrics=bundle
elif custom:
    try:
        model,catalog,profiles,metrics=load_existing(existing_key)
    except Exception as exc:
        st.error(f"Unable to load this dataset: {exc}")
        st.stop()
else:
    if not (ARTIFACTS/"metrics.json").exists():
        st.info("Run python train.py to create the recommendation artifacts, then reopen this app.")
        st.stop()
    model,catalog,profiles,metrics=load()
revision=(source,existing_key,st.session_state.get("custom_revision",0) if upload_mode else 0)
if st.session_state.get("data_revision")!=revision:
    st.session_state.data_revision=revision
    st.session_state.manual_likes=[]
    st.session_state.pop("profile",None)
cols=st.columns(3)
cols[0].metric("Interactions" if custom else "Historical ratings",f"{metrics['ratings']:,}")
cols[1].metric("Historical shoppers",f"{metrics['users']:,}")
cols[2].metric("Catalog items" if custom else "Catalog products",f"{metrics['items']:,}")

with st.sidebar:
    st.markdown('<div class="sidebar-brand">Personalization workspace</div><div class="sidebar-title">Recommendation controls</div>',unsafe_allow_html=True)
    st.caption("Configure the current shopper and personalize recommendations.")
    st.divider()
    profile=st.selectbox("Shopper profile",["New shopper"]+[p["name"] for p in profiles],help="Use a new profile or explore anonymized historical preferences.")
    method=st.selectbox("Recommendation approach",["Hybrid",*METHODS[:3]],help="Switch methods to compare the product ranking.")
    count=st.slider("Number of recommendations",5,20,10,5)
    if "profile" not in st.session_state or st.session_state.profile != profile:
        st.session_state.profile=profile
        st.session_state.manual_likes=[]
    if st.button("Clear added preferences",use_container_width=True):
        st.session_state.manual_likes=[]
    base=next((p for p in profiles if p["name"]==profile),{"liked":[],"seen":[]})
    liked=list(dict.fromkeys(base["liked"]+st.session_state.manual_likes))
    seen=set(base["seen"])|set(liked)
    st.divider()
    st.markdown('<div class="section-kicker">Active preferences</div>',unsafe_allow_html=True)
    st.write(f"**{len(liked)} liked products**")
    if not liked:
        st.markdown('<div class="side-info">Start by liking a product or searching the catalog. Your suggestions will adapt to your choices.</div>',unsafe_allow_html=True)
    for item in liked[-8:]:
        st.caption(catalog.iloc[item].title)
    if len(liked)>8: st.caption(f"+ {len(liked)-8} additional preferences")

tabs=st.tabs(["Discover & personalize","Model evaluation","How it works"])
with tabs[0]:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Catalog search</div>',unsafe_allow_html=True)
        search=st.text_input("Search the catalog",placeholder="Search item names…" if custom else "Search for Mario, PlayStation, racing, controllers…",label_visibility="collapsed")
        if search.strip():
            filtered=catalog[catalog.title.str.contains(search,case=False,regex=False,na=False)]
            matches=filtered.index.tolist()[:100]
            if matches:
                a,b=st.columns([4,1.4],vertical_alignment="bottom")
                x=a.selectbox("Select a product",matches,format_func=lambda i:catalog.iloc[i].title,key="search_result")
                if b.button("Add to my preferences",type="primary",use_container_width=True):
                    if x not in st.session_state.manual_likes: st.session_state.manual_likes.append(x)
                    st.rerun()
                st.caption(f"{len(filtered):,} matches · Select a product to use as a preference.")
            else: st.caption("No matching products. Try a different search.")
        else: st.caption("Search or like a suggested product to personalize your feed.")
    indices,parts=model.recommend(liked,seen,method,count)
    scores=model.score(parts,method)
    st.subheader("Recommended for you" if liked else "Popular items" if custom else "Popular gaming products")
    st.caption(f"{len(indices)} products · {method if liked else 'Popularity fallback'} · "+("Personalized using your preferences and historical ratings." if liked else "Like products to build your recommendation profile."))
    for start in range(0,len(indices),4):
        grid=st.columns(4,gap="medium")
        for rank,(col,i) in enumerate(zip(grid,indices[start:start+4]),start=start+1):
            i=int(i); row=catalog.iloc[i]
            if not liked or method=="Popularity":
                reason="Popular in historical interactions" if custom else "Popular with historical reviewers"
            elif method=="Collaborative":
                reason="Shared shopper preferences" if parts[1][i]>0 else "Popularity fallback"
            elif method=="Content":
                reason="Similar product details" if parts[2][i]>0 else "Popularity fallback"
            else:
                signals=[]
                if parts[1][i]>0: signals.append("Shared shopper preferences")
                if parts[2][i]>0: signals.append("similar product details")
                reason=" + ".join(signals) if signals else "Popularity signal"
            with col.container(border=True):
                st.markdown(card_html(row,rank,reason,float(scores[i])),unsafe_allow_html=True)
                if st.button("♡ Like",key=f"like_{i}",use_container_width=True):
                    st.session_state.manual_likes.append(i); st.rerun()
    st.caption("Ranking scores are relative recommendation signals, not probabilities or predicted ratings.")

with tabs[1]:
    k=metrics["k"]
    st.subheader(f"Held-out model performance · Top {k}")
    if custom:
        stats=metrics["data_quality"]
        a,b,c=st.columns(3)
        a.metric("Invalid rows removed",f"{stats['invalid_rows']:,}")
        b.metric("Duplicate interactions removed",f"{stats['duplicate_rows']:,}")
        c.metric("Items missing catalog details",f"{stats['missing_metadata']:,}")
        if stats.get("content_warning"): st.warning(stats["content_warning"])
        st.caption(f"Split: {metrics['split_strategy']} · {metrics['train']:,} training / {metrics['validation']:,} validation / {metrics['test']:,} test interactions")
        st.download_button("Download evaluation and mapping (JSON)",json.dumps(metrics,indent=2,default=float),file_name="recommendation-evaluation.json",mime="application/json")
        if not metrics["validation_sample_users"]: st.warning("No eligible validation users. Hybrid uses default rather than tuned weights.")
    if not metrics["test_metrics"]:
        st.warning("No eligible test users with earlier positive history and unseen held-out positive feedback. Collect more repeated interactions or revise the mapping. Recommendations can still run; no test metrics are claimed.")
    else:
        st.caption(f"{metrics['test_sample_users']:,} sampled warm-start test users · "+metrics.get("split_strategy","Chronological validation and test split"))
        results=pd.DataFrame(metrics["test_metrics"]).T.loc[list(METHODS)]
        results.columns=[f"Precision@{k}",f"Recall@{k}",f"NDCG@{k}","Catalog coverage"]
        winner=results[f"NDCG@{k}"].idxmax()
        a,b,c=st.columns(3)
        a.metric("Highest NDCG",f"{results[f'NDCG@{k}'].max():.2%}",winner,delta_color="off")
        b.metric("Highest recall",f"{results[f'Recall@{k}'].max():.2%}")
        c.metric("Test ratings",f"{metrics['test']:,}")
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Ranking quality by method</div>',unsafe_allow_html=True)
            chart_data=results[[f"NDCG@{k}",f"Recall@{k}"]].rename_axis("Method").reset_index().melt(id_vars="Method",var_name="Metric",value_name="Score")
            chart=alt.Chart(chart_data).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Score:Q",axis=alt.Axis(format=".1%"),title=None),
                y=alt.Y("Method:N",sort=list(METHODS),title=None),
                yOffset="Metric:N",
                color=alt.Color("Metric:N",scale=alt.Scale(range=["#2858CE","#8AA7EB"]),legend=alt.Legend(orient="top")),
                tooltip=["Method","Metric",alt.Tooltip("Score:Q",format=".2%")]
            ).properties(height=220).configure_view(stroke=None).configure_axis(gridColor="#e8edf5")
            st.altair_chart(chart,use_container_width=True)
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Metric comparison</div>',unsafe_allow_html=True)
            st.dataframe(results.style.format("{:.2%}"),use_container_width=True)
            st.caption(f"Training: {metrics['train']:,} · Validation: {metrics['validation']:,} · Test: {metrics['test']:,} interactions")
        st.info(f"{winner} has the highest held-out NDCG. Hybrid weights use validation when eligible users exist. These offline ranking metrics are not live conversion or click-through accuracy.")

with tabs[2]:
    st.subheader("Recommendation methodology")
    if custom:
        m=metrics["mapping"]
        st.caption("Selected text: "+", ".join(m["text"])+" · Categorical: "+", ".join(m["categorical"])+" · Numeric: "+", ".join(m["numeric"]))
    steps=[
        ("01","Popularity","Ranks products by historical positive-rating frequency with validation-tuned time decay. Used when a shopper has no preferences."),
        ("02","Collaborative filtering","Uses item-to-item cosine similarity on positive user-item interactions and co-rating shrinkage."),
        ("03","Content filtering","Compares TF-IDF product feature vectors created from titles, categories, descriptions, features, stores and details."),
        ("04","Hybrid ranking","Combines normalized signals using validation-selected weights and removes already reviewed or liked products.")
    ]
    for index,title,desc in steps:
        with st.container(border=True):
            a,b=st.columns([1,11])
            a.markdown(f"**{index}**")
            b.markdown(f"**{title}**")
            b.caption(desc)
    w=metrics["hybrid_weights"]
    a,b,c=st.columns(3)
    a.metric("Collaborative weight",f"{w[0]:.0%}")
    b.metric("Content weight",f"{w[1]:.0%}")
    c.metric("Popularity weight",f"{w[2]:.0%}")
    if metrics.get("popularity_half_life_days"): st.caption(f"Popularity time-decay half-life: {metrics['popularity_half_life_days']} days.")
    st.caption("Local inference · No neural networks or paid APIs · "+("Custom mapped catalog" if upload_mode else "Selected existing dataset" if custom else "Built-in Video Games catalog"))
