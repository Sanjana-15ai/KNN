import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import seaborn as sns
import warnings
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report
)
from sklearn.preprocessing import StandardScaler
import math

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="KNN · Neural Radar",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════
#  CSS — Neon Radar / Cyberpunk Terminal Theme
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Share+Tech+Mono&family=Exo+2:wght@300;400;600&display=swap');

/* ── Root ── */
html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    background-color: #020b14;
    color: #c8f0ff;
}
.stApp {
    background:
        radial-gradient(ellipse at 20% 20%, rgba(0,255,200,0.04) 0%, transparent 50%),
        radial-gradient(ellipse at 80% 80%, rgba(255,0,128,0.04) 0%, transparent 50%),
        repeating-linear-gradient(
            0deg,
            transparent,
            transparent 39px,
            rgba(0,255,200,0.03) 39px,
            rgba(0,255,200,0.03) 40px
        ),
        repeating-linear-gradient(
            90deg,
            transparent,
            transparent 39px,
            rgba(0,255,200,0.03) 39px,
            rgba(0,255,200,0.03) 40px
        ),
        #020b14;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020b14 0%, #030f1a 100%);
    border-right: 1px solid #00ffc840;
}
[data-testid="stSidebar"] * { color: #a0dce8 !important; }
[data-testid="stSidebar"] label {
    color: #00ffc8 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
}
[data-testid="stSidebar"] h2 {
    font-family: 'Orbitron', monospace !important;
    color: #00ffc8 !important;
    font-size: 0.85rem !important;
    letter-spacing: 3px !important;
    text-transform: uppercase;
    border-bottom: 1px solid #00ffc820;
    padding-bottom: 10px;
}
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #00ffc8 !important;
    box-shadow: 0 0 10px #00ffc8 !important;
}
[data-testid="stSidebar"] .stSlider div[data-baseweb="slider"] > div:first-child {
    background: #00ffc815 !important;
}
[data-testid="stSidebar"] .stSlider div[data-baseweb="slider"] > div:nth-child(2) {
    background: #00ffc8 !important;
}

/* ── Hero ── */
.hero {
    position: relative;
    border: 1px solid #00ffc830;
    border-radius: 4px;
    padding: 36px 44px;
    margin-bottom: 32px;
    overflow: hidden;
    background: linear-gradient(135deg, #020e18 0%, #030d1c 100%);
}
.hero::before {
    content: '';
    position: absolute; top: -1px; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00ffc8, #ff007f, transparent);
    animation: scanline 3s linear infinite;
}
@keyframes scanline {
    0%   { opacity: 1; }
    50%  { opacity: 0.3; }
    100% { opacity: 1; }
}
.hero-title {
    font-family: 'Orbitron', monospace;
    font-size: 2.6rem;
    font-weight: 900;
    letter-spacing: 4px;
    color: #ffffff;
    text-shadow: 0 0 20px #00ffc860, 0 0 60px #00ffc820;
    margin: 0;
}
.hero-title .accent { color: #00ffc8; text-shadow: 0 0 20px #00ffc8; }
.hero-title .accent2 { color: #ff007f; text-shadow: 0 0 20px #ff007f; }
.hero-sub {
    font-family: 'Share Tech Mono', monospace;
    color: #4a8fa8;
    font-size: 0.82rem;
    letter-spacing: 3px;
    margin-top: 10px;
    text-transform: uppercase;
}
.hero-badge {
    position: absolute;
    top: 20px; right: 28px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.68rem;
    color: #00ffc8;
    border: 1px solid #00ffc840;
    padding: 4px 12px;
    border-radius: 2px;
    letter-spacing: 2px;
    background: #00ffc808;
}

/* ── KPI cards ── */
.kpi-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 28px; }
.kpi {
    flex: 1; min-width: 130px;
    border-radius: 4px;
    padding: 18px 16px;
    position: relative;
    overflow: hidden;
}
.kpi::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
}
.kpi .num {
    font-family: 'Orbitron', monospace;
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1;
}
.kpi .lbl {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 6px;
    opacity: 0.7;
}
.kpi-cyan   { background: #00ffc808; border: 1px solid #00ffc830; color: #00ffc8; }
.kpi-cyan::after { background: #00ffc8; box-shadow: 0 0 8px #00ffc8; }
.kpi-pink   { background: #ff007f08; border: 1px solid #ff007f30; color: #ff007f; }
.kpi-pink::after { background: #ff007f; box-shadow: 0 0 8px #ff007f; }
.kpi-gold   { background: #ffd70008; border: 1px solid #ffd70030; color: #ffd700; }
.kpi-gold::after { background: #ffd700; box-shadow: 0 0 8px #ffd700; }
.kpi-violet { background: #bf7fff08; border: 1px solid #bf7fff30; color: #bf7fff; }
.kpi-violet::after { background: #bf7fff; box-shadow: 0 0 8px #bf7fff; }

/* ── Section label ── */
.sec {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #00ffc8;
    margin: 30px 0 12px 0;
    padding-left: 12px;
    border-left: 2px solid #00ffc8;
    position: relative;
}
.sec::before {
    content: '▶ ';
    color: #ff007f;
}

/* ── Prediction box ── */
.pred-wrap {
    border: 1px solid #00ffc830;
    border-radius: 4px;
    padding: 24px;
    background: radial-gradient(ellipse at center, #00ffc808 0%, transparent 70%);
    text-align: center;
}
.pred-species {
    font-family: 'Orbitron', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 4px;
}
.pred-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    color: #4a8fa8;
    letter-spacing: 3px;
    margin-top: 8px;
}
.s-setosa     { color: #00ffc8; text-shadow: 0 0 20px #00ffc880; }
.s-versicolor { color: #ff007f; text-shadow: 0 0 20px #ff007f80; }
.s-virginica  { color: #ffd700; text-shadow: 0 0 20px #ffd70080; }

/* ── Euclidean demo ── */
.dist-box {
    background: #00ffc808;
    border: 1px solid #00ffc820;
    border-radius: 4px;
    padding: 16px 20px;
    font-family: 'Share Tech Mono', monospace;
    color: #00ffc8;
    font-size: 1rem;
    text-align: center;
    letter-spacing: 2px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #020b1490;
    border-bottom: 1px solid #00ffc820;
    gap: 0;
    padding: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #4a8fa8;
    border-radius: 0;
    padding: 10px 18px;
    border-right: 1px solid #00ffc810;
}
.stTabs [aria-selected="true"] {
    background: #00ffc810 !important;
    color: #00ffc8 !important;
    border-bottom: 2px solid #00ffc8 !important;
}

/* ── Button ── */
.stButton > button {
    background: transparent;
    color: #00ffc8;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    border: 1px solid #00ffc8;
    border-radius: 2px;
    padding: 10px 28px;
    box-shadow: 0 0 12px #00ffc820, inset 0 0 12px #00ffc808;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: #00ffc815;
    box-shadow: 0 0 24px #00ffc840, inset 0 0 24px #00ffc810;
}

/* ── Slider track ── */
.stSlider [data-baseweb="slider"] { accent-color: #00ffc8; }

/* ── Data table ── */
[data-testid="stDataFrame"] {
    border: 1px solid #00ffc820;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  MATPLOTLIB THEME
# ══════════════════════════════════════════════════════
BG       = "#020b14"
PANEL    = "#030f1a"
CYAN     = "#00ffc8"
PINK     = "#ff007f"
GOLD     = "#ffd700"
VIOLET   = "#bf7fff"
GRID_C   = "#0d2535"
TEXT_C   = "#6aadcc"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   PANEL,
    "axes.edgecolor":   GRID_C,
    "axes.labelcolor":  TEXT_C,
    "axes.titlecolor":  CYAN,
    "xtick.color":      TEXT_C,
    "ytick.color":      TEXT_C,
    "grid.color":       GRID_C,
    "text.color":       TEXT_C,
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID_C,
    "font.family":      "monospace",
    "axes.titlesize":   11,
    "axes.titlepad":    14,
})

SPECIES_COLORS = [CYAN, PINK, GOLD]

# ══════════════════════════════════════════════════════
#  DATA & MODEL
# ══════════════════════════════════════════════════════
@st.cache_data
def load():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    df['target']  = iris.target
    return df, iris

@st.cache_resource
def build_model(k, metric, test_size, scale):
    iris = load_iris()
    X, y = iris.data, iris.target
    if scale:
        sc = StandardScaler()
        X  = sc.fit_transform(X)
    else:
        sc = None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
    knn.fit(X_tr, y_tr)
    y_pred  = knn.predict(X_te)
    acc     = accuracy_score(y_te, y_pred)
    cm      = confusion_matrix(y_te, y_pred)
    report  = classification_report(y_te, y_pred, target_names=iris.target_names, output_dict=True)
    cv_sc   = cross_val_score(knn, X, y, cv=5)
    return knn, X_tr, X_te, y_tr, y_te, y_pred, acc, cm, report, cv_sc, sc, iris

# ══════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙ KNN CONFIG")
    k       = st.slider("K  (Neighbors)", 1, 25, 3)
    metric  = st.selectbox("Distance Metric", ["euclidean","minkowski","manhattan","chebyshev"])
    test_sz = st.slider("Test Split", 0.10, 0.40, 0.20, 0.05)
    scale   = st.toggle("Feature Scaling (StandardScaler)", value=False)

    st.markdown("---")
    st.markdown("## 🎯 LIVE PREDICT")
    sl = st.slider("Sepal Length", 4.0, 8.0, 5.8, 0.1)
    sw = st.slider("Sepal Width",  1.5, 5.0, 3.0, 0.1)
    pl = st.slider("Petal Length", 1.0, 7.0, 3.7, 0.1)
    pw = st.slider("Petal Width",  0.1, 2.6, 1.2, 0.1)

    st.markdown("---")
    st.markdown("## 📐 EUCLID DEMO")
    x1 = st.number_input("x1", value=2.0)
    y1 = st.number_input("y1", value=5.0)
    x2 = st.number_input("x2", value=4.0)
    y2 = st.number_input("y2", value=1.0)
    dist = math.sqrt((x2-x1)**2 + (y2-y1)**2)
    st.markdown(f'<div class="dist-box">d = {dist:.4f}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  LOAD & TRAIN
# ══════════════════════════════════════════════════════
df, iris_raw = load()
knn, X_tr, X_te, y_tr, y_te, y_pred, acc, cm, report, cv_scores, scaler, iris_obj = \
    build_model(k, metric, test_sz, scale)

class_names   = iris_obj.target_names.tolist()
feature_names = iris_obj.feature_names
train_acc     = accuracy_score(y_tr, knn.predict(X_tr))

# ══════════════════════════════════════════════════════
#  HERO
# ══════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero">
  <div class="hero-badge">SYS · ONLINE</div>
  <div class="hero-title">
    <span class="accent">K</span>-NEAREST
    <span class="accent2"> N</span>EIGHBOR
    <span class="accent"> C</span>LASSIFIER
  </div>
  <div class="hero-sub">[ IRIS DATASET · {len(df)} SAMPLES · {len(feature_names)} FEATURES · K={k} · {metric.upper()} ]</div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  KPI STRIP
# ══════════════════════════════════════════════════════
st.markdown(f"""
<div class="kpi-row">
  <div class="kpi kpi-cyan">
    <div class="num">{acc*100:.1f}%</div>
    <div class="lbl">Test Accuracy</div>
  </div>
  <div class="kpi kpi-pink">
    <div class="num">{train_acc*100:.1f}%</div>
    <div class="lbl">Train Accuracy</div>
  </div>
  <div class="kpi kpi-gold">
    <div class="num">{cv_scores.mean()*100:.1f}%</div>
    <div class="lbl">CV Mean (5-fold)</div>
  </div>
  <div class="kpi kpi-violet">
    <div class="num">{k}</div>
    <div class="lbl">Neighbors (K)</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  LIVE PREDICTION
# ══════════════════════════════════════════════════════
inp = np.array([[sl, sw, pl, pw]])
if scaler:
    inp = scaler.transform(inp)
pred_idx   = knn.predict(inp)[0]
pred_proba = knn.predict_proba(inp)[0]
pred_name  = class_names[pred_idx]
css_sp     = {'setosa':'s-setosa','versicolor':'s-versicolor','virginica':'s-virginica'}.get(pred_name,'s-setosa')

st.markdown('<p class="sec">LIVE CLASSIFICATION OUTPUT</p>', unsafe_allow_html=True)
col_lv1, col_lv2 = st.columns([1, 2])

with col_lv1:
    st.markdown(f"""
    <div class="pred-wrap">
      <div class="pred-sub">CLASSIFIED AS</div>
      <div class="pred-species {css_sp}">IRIS<br>{pred_name.upper()}</div>
      <div class="pred-sub" style="margin-top:12px">
        SL:{sl} · SW:{sw} · PL:{pl} · PW:{pw}
      </div>
    </div>
    """, unsafe_allow_html=True)

with col_lv2:
    fig_pb, ax_pb = plt.subplots(figsize=(6, 2.5))
    bars = ax_pb.barh(class_names, pred_proba,
                      color=[CYAN, PINK, GOLD], height=0.45)
    ax_pb.set_xlim(0, 1.15)
    for bar, p in zip(bars, pred_proba):
        ax_pb.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height()/2,
                   f"{p*100:.1f}%", va='center', fontsize=10,
                   color=bar.get_facecolor(), fontweight='bold',
                   fontfamily='monospace')
    ax_pb.set_xlabel("Probability")
    ax_pb.set_title("CLASS PROBABILITY DISTRIBUTION", fontsize=9)
    ax_pb.grid(axis='x', alpha=0.2)
    for spine in ax_pb.spines.values():
        spine.set_edgecolor(GRID_C)
    st.pyplot(fig_pb)

# ══════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "◈ DATASET", "◈ SCATTER MAP", "◈ DECISION BOUNDARY",
    "◈ CONFUSION MATRIX", "◈ K ANALYSIS"
])

# ── TAB 1: DATASET ──────────────────────────────────
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Samples", 150)
    c2.metric("Classes", 3)
    c3.metric("Features", 4)

    st.markdown('<p class="sec">RAW DATA STREAM</p>', unsafe_allow_html=True)
    df_display = df.drop('target', axis=1, errors='ignore')
    st.dataframe(
        df_display.style.background_gradient(
            cmap='Blues', subset=df_display.select_dtypes('number').columns
        ),
        use_container_width=True, height=280
    )

    st.markdown('<p class="sec">FEATURE STATISTICS</p>', unsafe_allow_html=True)
    desc = df.drop(['target'], axis=1, errors='ignore').groupby('species').mean().round(2)
    st.dataframe(desc.style.background_gradient(cmap='cool'), use_container_width=True)

    st.markdown('<p class="sec">CLASS BALANCE</p>', unsafe_allow_html=True)
    fig_pie, ax_pie = plt.subplots(figsize=(5, 3.5))
    counts = df['species'].value_counts()
    wedges, texts, autotexts = ax_pie.pie(
        counts, labels=counts.index,
        colors=SPECIES_COLORS,
        autopct='%1.0f%%', startangle=90,
        wedgeprops=dict(edgecolor=BG, linewidth=2),
        textprops={'color': TEXT_C, 'fontsize': 10, 'fontfamily': 'monospace'}
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontweight('bold')
    ax_pie.set_title("SPECIES DISTRIBUTION")
    st.pyplot(fig_pie)

# ── TAB 2: SCATTER MAP ──────────────────────────────
with tab2:
    st.markdown('<p class="sec">FEATURE SCATTER MATRIX</p>', unsafe_allow_html=True)
    feat_x = st.selectbox("X Axis", feature_names, index=2, key='sx')
    feat_y = st.selectbox("Y Axis", feature_names, index=3, key='sy')

    fig_sc, ax_sc = plt.subplots(figsize=(8, 5))
    for i, (sp, col) in enumerate(zip(class_names, SPECIES_COLORS)):
        mask = df['species'] == sp
        ax_sc.scatter(df.loc[mask, feat_x], df.loc[mask, feat_y],
                      color=col, alpha=0.75, s=55, edgecolors=BG,
                      linewidth=0.8, label=sp,
                      zorder=3)
        # Glow effect
        ax_sc.scatter(df.loc[mask, feat_x], df.loc[mask, feat_y],
                      color=col, alpha=0.12, s=200, zorder=2)

    # User point
    xi = feature_names.index(feat_x)
    yi = feature_names.index(feat_y)
    ax_sc.scatter([inp[0, xi] if not scale else iris_obj.data[:, xi].mean()],
                  [inp[0, yi] if not scale else iris_obj.data[:, yi].mean()],
                  marker='*', s=500, color='white', zorder=10,
                  edgecolors=CYAN, linewidth=1.5, label='Your Input ★')
    ax_sc.set_xlabel(feat_x)
    ax_sc.set_ylabel(feat_y)
    ax_sc.set_title(f"{feat_x}  ×  {feat_y}")
    ax_sc.legend(fontsize=9)
    ax_sc.grid(alpha=0.2)
    for sp in ax_sc.spines.values():
        sp.set_edgecolor(GRID_C)
    st.pyplot(fig_sc)

    st.markdown('<p class="sec">CORRELATION HEATMAP</p>', unsafe_allow_html=True)
    fig_hm, ax_hm = plt.subplots(figsize=(7, 4))
    corr = df[list(feature_names)].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm',
                linewidths=0.5, linecolor=BG, ax=ax_hm,
                annot_kws={"size": 10, "color": "white", "fontfamily": "monospace"})
    ax_hm.tick_params(colors=TEXT_C)
    ax_hm.set_title("FEATURE CORRELATION MATRIX")
    st.pyplot(fig_hm)

# ── TAB 3: DECISION BOUNDARY ────────────────────────
with tab3:
    st.markdown('<p class="sec">2D DECISION BOUNDARY VISUALISATION</p>', unsafe_allow_html=True)
    bx = st.selectbox("Feature 1 (X)", feature_names, index=2, key='bx')
    by = st.selectbox("Feature 2 (Y)", feature_names, index=3, key='by')

    xi2 = feature_names.index(bx)
    yi2 = feature_names.index(by)
    X2  = iris_obj.data[:, [xi2, yi2]]
    y2  = iris_obj.target

    knn2 = KNeighborsClassifier(n_neighbors=k, metric=metric)
    knn2.fit(X2, y2)

    h = 0.04
    x_min, x_max = X2[:,0].min()-0.5, X2[:,0].max()+0.5
    y_min, y_max = X2[:,1].min()-0.5, X2[:,1].max()+0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = knn2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig_db, ax_db = plt.subplots(figsize=(9, 5.5))
    cmap_bg = ListedColormap(["#00ffc808","#ff007f08","#ffd70008"])
    cmap_pt = ListedColormap([CYAN, PINK, GOLD])

    ax_db.contourf(xx, yy, Z, alpha=0.35, cmap=cmap_bg)
    ax_db.contour( xx, yy, Z, colors=[CYAN, PINK, GOLD], linewidths=0.8, alpha=0.5)
    scatter = ax_db.scatter(X2[:,0], X2[:,1], c=y2, cmap=cmap_pt,
                            edgecolors=BG, s=50, linewidth=0.8, zorder=5)
    ax_db.set_xlabel(bx)
    ax_db.set_ylabel(by)
    ax_db.set_title(f"DECISION BOUNDARY  |  K={k}  |  {metric.upper()}")
    patches = [mpatches.Patch(color=c, label=n) for c, n in zip(SPECIES_COLORS, class_names)]
    ax_db.legend(handles=patches, fontsize=9)
    ax_db.grid(alpha=0.15)
    for sp in ax_db.spines.values():
        sp.set_edgecolor(GRID_C)
    st.pyplot(fig_db)

# ── TAB 4: CONFUSION MATRIX ─────────────────────────
with tab4:
    st.markdown('<p class="sec">CONFUSION MATRIX</p>', unsafe_allow_html=True)
    col_cm1, col_cm2 = st.columns(2)

    with col_cm1:
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d',
                    cmap=sns.dark_palette(CYAN, as_cmap=True),
                    xticklabels=class_names, yticklabels=class_names,
                    linewidths=1, linecolor=BG, ax=ax_cm,
                    annot_kws={"size": 14, "weight": "bold", "color": "white"})
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        ax_cm.set_title("RAW CONFUSION MATRIX")
        ax_cm.tick_params(colors=TEXT_C)
        st.pyplot(fig_cm)

    with col_cm2:
        cm_n = cm.astype(float) / cm.sum(axis=1)[:, None]
        fig_cn, ax_cn = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm_n, annot=True, fmt='.2f',
                    cmap=sns.dark_palette(PINK, as_cmap=True),
                    xticklabels=class_names, yticklabels=class_names,
                    linewidths=1, linecolor=BG, ax=ax_cn,
                    annot_kws={"size": 13, "weight": "bold", "color": "white"})
        ax_cn.set_xlabel("Predicted")
        ax_cn.set_ylabel("Actual")
        ax_cn.set_title("NORMALISED CONFUSION MATRIX")
        ax_cn.tick_params(colors=TEXT_C)
        st.pyplot(fig_cn)

    st.markdown('<p class="sec">CLASSIFICATION REPORT</p>', unsafe_allow_html=True)
    metrics = ['precision','recall','f1-score']
    rows = {c: {m: report[c][m] for m in metrics} for c in class_names}
    rows['macro avg']    = {m: report['macro avg'][m] for m in metrics}
    rows['weighted avg'] = {m: report['weighted avg'][m] for m in metrics}
    rdf = pd.DataFrame(rows).T
    st.dataframe(
        rdf.style.background_gradient(cmap='cool', subset=metrics)
               .format({m: '{:.3f}' for m in metrics}),
        use_container_width=True
    )

# ── TAB 5: K ANALYSIS ───────────────────────────────
with tab5:
    st.markdown('<p class="sec">ACCURACY vs K — FIND OPTIMAL NEIGHBORS</p>', unsafe_allow_html=True)

    iris2 = load_iris()
    X_all, y_all = iris2.data, iris2.target
    k_range = range(1, 31)
    train_accs, test_accs, cv_means = [], [], []

    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_all, y_all, test_size=test_sz, random_state=42, stratify=y_all)
    for ki in k_range:
        m = KNeighborsClassifier(n_neighbors=ki, metric=metric)
        m.fit(X_tr2, y_tr2)
        train_accs.append(accuracy_score(y_tr2, m.predict(X_tr2)))
        test_accs.append(accuracy_score(y_te2, m.predict(X_te2)))
        cv_means.append(cross_val_score(m, X_all, y_all, cv=5).mean())

    fig_k, ax_k = plt.subplots(figsize=(10, 4))
    ax_k.plot(k_range, [a*100 for a in train_accs], color=PINK,   lw=2, label='Train', linestyle='--', alpha=0.8)
    ax_k.plot(k_range, [a*100 for a in test_accs],  color=CYAN,   lw=2.5, label='Test',  marker='o', markersize=4)
    ax_k.plot(k_range, [a*100 for a in cv_means],   color=GOLD,   lw=1.5, label='CV-5',  linestyle=':', alpha=0.9)
    ax_k.axvline(k, color='white', lw=1.5, linestyle='--', alpha=0.5, label=f'Current K={k}')

    best_k = k_range[np.argmax(test_accs)]
    ax_k.axvline(best_k, color=CYAN, lw=1, alpha=0.4)
    ax_k.scatter([best_k], [max(test_accs)*100], color=CYAN, s=120, zorder=5,
                 edgecolors='white', linewidth=1.5)

    ax_k.set_xlabel("K (Number of Neighbors)")
    ax_k.set_ylabel("Accuracy (%)")
    ax_k.set_title(f"K vs ACCURACY  |  Best Test K = {best_k}")
    ax_k.legend(fontsize=9)
    ax_k.grid(alpha=0.2)
    ax_k.set_ylim(60, 105)
    for sp in ax_k.spines.values():
        sp.set_edgecolor(GRID_C)
    st.pyplot(fig_k)

    st.markdown('<p class="sec">5-FOLD CROSS VALIDATION SCORES</p>', unsafe_allow_html=True)
    fig_cv, ax_cv = plt.subplots(figsize=(8, 3))
    folds = [f"Fold {i+1}" for i in range(5)]
    bar_colors = [CYAN if s == cv_scores.max() else VIOLET for s in cv_scores]
    bars = ax_cv.bar(folds, cv_scores * 100, color=bar_colors, width=0.5)
    ax_cv.axhline(cv_scores.mean()*100, color=GOLD, lw=2, linestyle='--', label=f'Mean = {cv_scores.mean()*100:.2f}%')
    for bar, s in zip(bars, cv_scores):
        ax_cv.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f"{s*100:.1f}%", ha='center', va='bottom', fontsize=9,
                   color='white', fontfamily='monospace')
    ax_cv.set_ylabel("Accuracy (%)")
    ax_cv.set_title(f"CROSS VALIDATION  |  K={k}  |  {metric.upper()}")
    ax_cv.legend(fontsize=9)
    ax_cv.grid(axis='y', alpha=0.2)
    ax_cv.set_ylim(60, 108)
    for sp in ax_cv.spines.values():
        sp.set_edgecolor(GRID_C)
    st.pyplot(fig_cv)

# ══════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#0d3a52;font-family:Share Tech Mono,monospace;'
    'font-size:0.72rem;letter-spacing:3px;">'
    '[ KNN · NEURAL RADAR · IRIS CLASSIFICATION · BUILT WITH STREAMLIT ]'
    '</div>',
    unsafe_allow_html=True
)