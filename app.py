# Facebook Ads - Click Prediction | Analyst dashboard
# Run with:  streamlit run app.py
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import core
from core import TIME, SAL, TARGET, BASE_FEATURES

st.set_page_config(page_title="Facebook-ads-assignment", page_icon="📊", layout="wide")

BLUE, GREY, RED, GREEN = "#1877F2", "#9AA0A6", "#E4572E", "#2E9E6B"
CMAP = {"No": "#C5CAD3", "Yes": BLUE}
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
[data-testid="stMetric"] {background:#E7F3FF; border-left:4px solid #1877F2; padding:14px 16px; border-radius:10px;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {color:#1877F2 !important;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {color:#1C1E21 !important;}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {color:#1C1E21 !important;}
.callout {color:#1C1E21; border-left:4px solid #1877F2; background:#F0F6FF; padding:12px 16px; border-radius:6px; margin:8px 0 16px 0;}
.warn {color:#1C1E21; border-left:4px solid #E4572E; background:#FFF4F0; padding:12px 16px; border-radius:6px; margin:8px 0 16px 0;}
</style>""", unsafe_allow_html=True)


def callout(text, kind="callout"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def style(fig, h=420):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


# ------------------------------------------------------------------ data & models (cached)
@st.cache_data
def get_data():
    return core.engineer(core.load_raw("facebook_ads.csv"))


@st.cache_resource(show_spinner="Training and cross-validating models (one-off, ~10s)...")
def get_models(_df):
    return core.run_modelling(_df)


full = get_data()
M = get_models(full)

# ------------------------------------------------------------------ sidebar
import os
for _p in ("logo.png", "assets/logo.png"):      # put your own logo file next to app.py
    if os.path.exists(_p):
        st.sidebar.image(_p, width=110)
        break
st.sidebar.title("📊 Facebook-ads-assignment")
st.sidebar.caption("Click-through analysis & prediction")
page = st.sidebar.radio("Navigate", [
    "1 · Executive Summary", "2 · Data Quality", "3 · Distributions", "4 · Relationships",
    "5 · Segments & Geography", "6 · Statistical Tests", "7 · Models", "8 · Predict a User", "9 · Batch Scoring"])

st.sidebar.markdown("---")
st.sidebar.subheader("Filters (EDA pages)")
conts = st.sidebar.multiselect("Continent", sorted(full["Continent"].unique()), default=sorted(full["Continent"].unique()))
t_rng = st.sidebar.slider("Time on site (min)", float(full[TIME].min()), float(full[TIME].max()),
                          (float(full[TIME].min()), float(full[TIME].max())))
s_rng = st.sidebar.slider("Salary", 0, int(full[SAL].max()), (0, int(full[SAL].max())), step=1000)
df = full[full["Continent"].isin(conts) & full[TIME].between(*t_rng) & full[SAL].between(*s_rng)]
st.sidebar.caption(f"{len(df):,} of {len(full):,} users selected")
if len(df) < 30:
    st.warning("Filter leaves fewer than 30 users — charts will be unreliable.")

# ================================================================== 1. EXECUTIVE SUMMARY
if page.startswith("1"):
    st.title("Will a user click the ad?")
    st.caption("End-to-end analysis of 499 Facebook ad impressions: data quality → EDA → statistical testing → modelling → deployment")
    cmp_ = M["comparison"]; best = cmp_.iloc[0]
    c = st.columns(5)
    c[0].metric("Users", f"{len(full):,}")
    c[1].metric("Click rate", f"{full[TARGET].mean():.1%}")
    c[2].metric("Avg time on site", f"{full[TIME].mean():.1f} min")
    c[3].metric("Avg salary", f"{full[SAL].mean():,.0f}")
    c[4].metric(f"CV ROC-AUC ({best['Model']})", f"{best['roc_auc']:.3f}")

    st.subheader("Key findings")
    y1, y0 = full[full[TARGET] == 1], full[full[TARGET] == 0]
    cont_p = core.hypothesis_tests(full).query("Feature=='Continent'")["p-value"].iloc[0]
    st.markdown(f"""
1. **Two variables explain almost everything.** Clickers spend **{y1[TIME].mean():.0f} min** on site vs **{y0[TIME].mean():.0f} min** for non-clickers
   and earn **{y1[SAL].mean():,.0f}** vs **{y0[SAL].mean():,.0f}** (both differences: Cohen's d ≈ 1.7, p < 0.001).
2. **The classes are balanced** ({full[TARGET].mean():.1%} clicked), so accuracy is a fair metric and no resampling is needed.
3. **Geography and e-mail domain carry no signal.** Continent (χ² p = {cont_p:.2f}) and e-mail TLD show no association with clicking,
   and adding them to the model does not improve ROC-AUC (see *Models → ablation*).
4. **A simple model wins.** {best['Model']} reaches **{best['accuracy']:.1%} accuracy / {best['roc_auc']:.3f} ROC-AUC** in 3×5 repeated cross-validation —
   more complex models (Random Forest, Gradient Boosting, SVM) are statistically no better.
5. **Both variables are needed.** Each alone gives ROC-AUC ≈ 0.89; together 0.96. Users high on *both* time and salary click **95%** of the time and generate **66%** of all clicks; users high on only one convert at ≈ 49%; low on both, ≈ 6%.
""")
    callout("<b>How to read the accuracy figure.</b> The headline number is the <b>cross-validated</b> accuracy (≈ 90–91%), not the single hold-out score. "
            f"The 25% hold-out set has only {M['holdout']['n_test']} users, so its score ({M['holdout']['accuracy']:.1%}) has a wide confidence interval "
            f"(≈ ±{1.96*np.sqrt(M['holdout']['accuracy']*(1-M['holdout']['accuracy'])/M['holdout']['n_test']):.1%}) and is optimistic by luck of the split.")

    st.subheader("Limitations & data caveats")
    callout("""• <b>Small sample</b> (n = 499) → model estimates have ±1.5–2 pt uncertainty. The learning curve shows performance has plateaued, so more rows would mostly tighten the estimate.<br>
• <b>Only 2 real predictors.</b> Country, name and e-mail look synthetic / non-informative; they are kept for transparency and tested, not used.<br>
• <b>Capped values:</b> Time Spent on Site is pinned at 60 and Salary at 100,000 for the top records (likely a cap in the source) — see <i>Data Quality</i>.<br>
• <b>Association ≠ causation.</b> The model predicts who is likely to click; it does not show that raising time on site would cause clicks.""", "warn")

# ================================================================== 2. DATA QUALITY
elif page.startswith("2"):
    st.title("Data Quality Audit")
    raw = full[["Names", "emails", "Country", TIME, SAL, TARGET]]
    c = st.columns(4)
    c[0].metric("Rows", f"{len(raw):,}"); c[1].metric("Columns", raw.shape[1])
    c[2].metric("Missing cells", int(raw.isna().sum().sum())); c[3].metric("Duplicate rows", int(raw.duplicated().sum()))

    st.subheader("Schema & completeness")
    schema = pd.DataFrame({"dtype": raw.dtypes.astype(str), "non-null": raw.notna().sum(), "unique": raw.nunique(),
                           "example": raw.iloc[0].astype(str)})
    st.dataframe(schema, width="stretch")

    st.subheader("Checks performed")
    dup_names = full["Names"][full["Names"].duplicated(keep=False)].unique().tolist()
    capped_t, capped_s = int((full[TIME] >= full[TIME].max()).sum()), int((full[SAL] >= full[SAL].max()).sum())
    near0 = full[full[SAL] < 1000]
    checks = pd.DataFrame([
        ["Missing values", "None found", "✅ OK"],
        ["Exact duplicate rows", "0", "✅ OK"],
        ["Duplicate e-mails", str(int(full["emails"].duplicated().sum())), "✅ OK"],
        ["Duplicate first names", f"{', '.join(dup_names)} (different e-mails → different people)", "ℹ️ Info"],
        ["Values pinned at ceiling", f"Time = {full[TIME].max():.0f} min ({capped_t} row), Salary = {full[SAL].max():,.0f} ({capped_s} row)", "⚠️ Possible cap"],
        ["Implausible salary", f"{len(near0)} row with Salary < 1,000 (value {near0[SAL].min():,.0f})" if len(near0) else "None", "⚠️ Review"],
        ["Target balance", f"{full[TARGET].mean():.1%} clicked", "✅ Balanced"],
        ["Text encoding", "File is ISO-8859-1 (not UTF-8) — read with encoding='ISO-8859-1'", "ℹ️ Info"],
        ["Country names", "14 non-standard names (e.g. 'Korea, South') mapped manually to continents", "ℹ️ Handled"],
    ], columns=["Check", "Result", "Status"])
    st.dataframe(checks, width="stretch", hide_index=True)

    st.subheader("Outlier & distribution diagnostics (IQR rule, 1.5×)")
    ot = core.outlier_table(full)
    st.dataframe(ot.style.format({"Lower fence": "{:,.1f}", "Upper fence": "{:,.1f}", "Skew": "{:.2f}",
                                  "Kurtosis": "{:.2f}", "Shapiro p": "{:.3f}"}), width="stretch", hide_index=True)
    callout("Both numeric variables are close to normal (skew ≈ 0, Shapiro p > 0.05) with 1–2 mild outliers each. "
            "Outliers were <b>kept</b>: they are plausible values, and the models used (logistic regression, NB, trees) are not sensitive to a handful of points.")

    st.subheader("Browse the data")
    show_pii = st.toggle("Show names and e-mails", value=False)
    cols = ["Names", "emails"] if show_pii else []
    st.dataframe(df[cols + ["Country", "Continent", TIME, SAL, "Clicked Text"]].reset_index(drop=True), width="stretch", height=320)
    st.download_button("Download filtered data (CSV)", df.drop(columns=["Names", "emails"]).to_csv(index=False), "filtered_data.csv")

# ================================================================== 3. DISTRIBUTIONS
elif page.startswith("3"):
    st.title("Univariate Analysis")
    st.caption("How each variable is distributed, and how the two click groups differ.")
    var = st.radio("Variable", [TIME, SAL], horizontal=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.histogram(df, x=var, color="Clicked Text", barmode="overlay", opacity=.65, nbins=30,
                           marginal="box", color_discrete_map=CMAP, title=f"{var} by click outcome")
        st.plotly_chart(style(fig, 480), width="stretch")
    with c2:
        fig = px.violin(df, y=var, x="Clicked Text", color="Clicked Text", box=True, points="all",
                        color_discrete_map=CMAP, title="Violin + box + points")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig, 480), width="stretch")

    st.subheader("Summary statistics by outcome")
    d = df.groupby("Clicked Text")[var].describe()[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    st.dataframe(d.style.format("{:,.1f}"), width="stretch")

    st.subheader("Click rate by band")
    band = "Time Band" if var == TIME else "Salary Band"
    g = df.groupby(band, observed=True)[TARGET].agg(["mean", "sum", "count"]).reset_index()
    ci = g.apply(lambda r: core.wilson(r["sum"], r["count"]), axis=1)
    g["lo"], g["hi"] = [x[0] for x in ci], [x[1] for x in ci]
    fig = go.Figure(go.Bar(x=g[band].astype(str), y=g["mean"], marker_color=BLUE,
                           error_y=dict(type="data", symmetric=False, array=g["hi"] - g["mean"], arrayminus=g["mean"] - g["lo"]),
                           text=[f"{m:.0%}<br>n={n}" for m, n in zip(g["mean"], g["count"])], textposition="outside"))
    fig.update_layout(title=f"Click rate by {var} band (95% Wilson CI)", yaxis_tickformat=".0%", yaxis_range=[0, 1.1])
    st.plotly_chart(style(fig), width="stretch")
    callout("Click rate climbs steeply and almost monotonically with both variables — from a few % in the lowest band to ~90%+ in the highest. "
            "Error bars show the uncertainty from small band sizes.")

# ================================================================== 4. RELATIONSHIPS
elif page.startswith("4"):
    st.title("Bivariate & Multivariate Analysis")
    fig = px.scatter(df, x=TIME, y=SAL, color="Clicked Text", color_discrete_map=CMAP, opacity=.8,
                     marginal_x="histogram", marginal_y="histogram", trendline=None,
                     title="Time on site vs salary — the two classes are separable", hover_data=["Country"])
    st.plotly_chart(style(fig, 560), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        corr = df[[TIME, SAL, TARGET]].corr(method=st.radio("Correlation", ["pearson", "spearman"], horizontal=True))
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation matrix")
        st.plotly_chart(style(fig, 380), width="stretch")
    with c2:
        tb, sb = "Time Band", "Salary Band"
        pv = df.pivot_table(index=sb, columns=tb, values=TARGET, aggfunc="mean", observed=False)
        cnt = df.pivot_table(index=sb, columns=tb, values=TARGET, aggfunc="count", observed=False)
        fig = px.imshow(pv.iloc[::-1], text_auto=".0%", color_continuous_scale="Blues", aspect="auto",
                        title="Click rate: Salary band × Time band", labels=dict(color="Click rate"))
        st.plotly_chart(style(fig, 380), width="stretch")
    st.caption("Empty cells = no users in that combination. Rates in cells with n < 10 are unstable — see counts below.")
    with st.expander("Users per cell"):
        st.dataframe(cnt.iloc[::-1].fillna(0).astype(int), width="stretch")

    callout(f"Time and salary are only moderately correlated with each other (r ≈ {df[[TIME, SAL]].corr().iloc[0,1]:.2f}), so each carries <b>independent</b> information about clicking. "
            "The heat-map shows the interaction: the top-right corner (high time & high salary) is almost all clickers, bottom-left almost none.")

    st.subheader("Density of each class")
    fig = px.density_contour(df, x=TIME, y=SAL, color="Clicked Text", color_discrete_map=CMAP,
                             title="2-D density contours by outcome")
    st.plotly_chart(style(fig, 460), width="stretch")

# ================================================================== 5. SEGMENTS & GEOGRAPHY
elif page.startswith("5"):
    st.title("Segments & Geography")
    st.subheader("Behavioural segments (median split on time and salary)")
    seg = df.groupby("Segment")[TARGET].agg(users="count", clicks="sum", click_rate="mean").reset_index()
    seg["share_of_users"] = seg["users"] / seg["users"].sum(); seg["share_of_clicks"] = seg["clicks"] / seg["clicks"].sum()
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.bar(seg.sort_values("click_rate"), x="click_rate", y="Segment", orientation="h", text=seg.sort_values("click_rate")["click_rate"].map("{:.0%}".format),
                     color_discrete_sequence=[BLUE], title="Click rate by segment")
        fig.update_xaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(style(fig, 330), width="stretch")
    with c2:
        st.dataframe(seg.style.format({"click_rate": "{:.1%}", "share_of_users": "{:.1%}", "share_of_clicks": "{:.1%}"}),
                     width="stretch", hide_index=True)
    callout("<b>Targeting implication:</b> the 'High time / High salary' segment converts at ~95% and produces about two-thirds of all clicks. "
            "'Low time / Low salary' users almost never click — excluding them from the audience is the easiest way to cut wasted spend.")

    st.subheader("Geography")
    g = df.groupby("Continent")[TARGET].agg(users="count", clicks="sum", rate="mean").reset_index()
    ci = g.apply(lambda r: core.wilson(r["clicks"], r["users"]), axis=1); g["lo"], g["hi"] = [x[0] for x in ci], [x[1] for x in ci]
    g = g.sort_values("rate")
    fig = go.Figure(go.Bar(x=g["Continent"], y=g["rate"], marker_color=GREY,
                           error_y=dict(type="data", symmetric=False, array=g["hi"] - g["rate"], arrayminus=g["rate"] - g["lo"]),
                           text=[f"n={n}" for n in g["users"]], textposition="outside"))
    fig.add_hline(y=full[TARGET].mean(), line_dash="dash", line_color=RED, annotation_text="overall rate")
    fig.update_layout(title="Click rate by continent (95% CI)", yaxis_tickformat=".0%", yaxis_range=[0, 1.1])
    st.plotly_chart(style(fig), width="stretch")
    cont_p = core.hypothesis_tests(full).query("Feature=='Continent'")["p-value"].iloc[0]
    callout("All continent confidence intervals overlap the overall rate — differences are consistent with random variation "
            f"(χ² test p = {cont_p:.2f} on the next page). Antarctica (n = 10) is tiny and should not be interpreted.")

    c1, c2 = st.columns(2)
    with c1:
        cc = df.groupby("Country")[TARGET].agg(users="count", rate="mean").reset_index()
        cc = cc[cc["users"] >= 5].sort_values("rate", ascending=False)
        st.markdown("**Countries with ≥ 5 users**")
        st.dataframe(cc.style.format({"rate": "{:.0%}"}), width="stretch", hide_index=True, height=300)
    with c2:
        t = df.groupby("Email TLD")[TARGET].agg(users="count", rate="mean").reset_index().sort_values("rate")
        fig = px.bar(t, x="Email TLD", y="rate", text=t["rate"].map("{:.0%}".format), color_discrete_sequence=[GREY], title="Click rate by e-mail TLD")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(style(fig, 320), width="stretch")

    map_df = full.groupby("Country")[TARGET].agg(users="count", rate="mean").reset_index()
    fig = px.choropleth(map_df, locations="Country", locationmode="country names", color="rate",
                        color_continuous_scale="Blues", title="Click rate by country (map; 1–6 users per country, treat as exploratory)")
    st.plotly_chart(style(fig, 460), width="stretch")

# ================================================================== 6. STATISTICAL TESTS
elif page.startswith("6"):
    st.title("Statistical Hypothesis Tests")
    st.caption("Do clickers differ from non-clickers? Tested on the full dataset (not filtered).")
    ht = core.hypothesis_tests(full)
    st.dataframe(ht.style.format({"Statistic": "{:,.2f}", "p-value": "{:.2e}"}), width="stretch", hide_index=True)
    callout("""<b>Method.</b> Numeric features: Welch t-test (no equal-variance assumption) confirmed with the non-parametric Mann-Whitney U, plus Cohen's d for effect size.
    Categorical features: χ² test of independence with Cramér's V.<br>
    <b>Result.</b> Time on site and salary differ massively between groups (d ≈ 1.7 = very large effect). Continent and e-mail TLD show no significant association.<br>
    <b>Caveat on Country:</b> with 210 countries and ≈ 2 users each, most cells have expected counts &lt; 5, so χ² is unreliable and Cramér's V is inflated by sparsity — country is not usable as a predictor in this sample.""")

    st.subheader("Effect size visual")
    rows = []
    for v in BASE_FEATURES:
        for lab, g in full.groupby("Clicked Text"):
            rows.append({"Feature": v, "Clicked": lab, "mean": g[v].mean(), "ci": 1.96 * g[v].std() / np.sqrt(len(g))})
    ef = pd.DataFrame(rows)
    fig = make_subplots(rows=1, cols=2, subplot_titles=BASE_FEATURES)
    for i, v in enumerate(BASE_FEATURES, 1):
        d = ef[ef.Feature == v]
        fig.add_trace(go.Bar(x=d["Clicked"], y=d["mean"], error_y=dict(type="data", array=d["ci"]),
                             marker_color=[CMAP[c] for c in d["Clicked"]], showlegend=False), row=1, col=i)
    fig.update_layout(title="Group means with 95% CI")
    st.plotly_chart(style(fig, 360), width="stretch")

# ================================================================== 7. MODELS
elif page.startswith("7"):
    st.title("Modelling")
    cmp_ = M["comparison"]; H = M["holdout"]
    st.markdown("**Protocol:** features = Time & Salary (standardised inside a pipeline → no leakage). Models compared with **3×5 repeated stratified cross-validation** (15 fits each), "
                f"ranked by ROC-AUC. Final model = **{M['best_name']}**, additionally scored on a 25% stratified hold-out set (n = {H['n_test']}).")

    st.subheader("Model comparison (cross-validated)")
    t = cmp_[["Model", "accuracy", "precision", "recall", "f1", "roc_auc", "roc_auc_std"]].rename(columns={
        "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "roc_auc_std": "AUC ± SD"})
    st.dataframe(t.style.format({c: "{:.3f}" for c in t.columns if c != "Model"}).background_gradient(subset=["ROC-AUC"], cmap="Blues"),
                 width="stretch", hide_index=True)
    fig = go.Figure(go.Bar(x=cmp_["Model"], y=cmp_["roc_auc"], error_y=dict(type="data", array=cmp_["roc_auc_std"]), marker_color=BLUE))
    fig.update_layout(title="ROC-AUC by model (mean ± SD across 25 folds)", yaxis_range=[0.88, 1.0])
    st.plotly_chart(style(fig, 360), width="stretch")
    callout("Top models are within one standard deviation of each other: the differences are <b>not statistically meaningful</b>. "
            "By parsimony the simplest, most interpretable one (logistic regression) is preferred. "
            "<br><i>Note on the previous version:</i> the earlier ‘93.9% test accuracy’ came from a single train/test split; cross-validation shows the realistic figure is ≈ 90–91%.")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for name, (f, tp, a) in M["roc"].items():
            fig.add_trace(go.Scatter(x=f, y=tp, mode="lines", name=f"{name} ({a:.3f})",
                                     line=dict(width=3 if name == M["best_name"] else 1.3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Chance"))
        fig.update_layout(title="ROC curves (out-of-fold predictions)", xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(style(fig, 440), width="stretch")
    with c2:
        ab = M["ablation"]
        fig = go.Figure(go.Bar(x=ab["Feature set"], y=ab["ROC-AUC"], error_y=dict(type="data", array=ab["ROC-AUC std"]),
                               marker_color=[BLUE, GREY, GREY, GREY]))
        fig.update_layout(title="Does adding features help? (Logistic Regression)", yaxis_range=[0.94, 0.975])
        st.plotly_chart(style(fig, 440), width="stretch")
    callout("<b>Feature ablation:</b> engineered features, continent and e-mail TLD give no gain (or a slight loss) in ROC-AUC. "
            "Extra features were tested honestly and rejected — the 2-feature model is the right one.")

    st.subheader(f"Hold-out performance — {M['best_name']}")
    c = st.columns(6)
    for col, (k, lab) in zip(c, [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("brier", "Brier ↓")]):
        col.metric(lab, f"{H[k]:.3f}")
    lo, hi = core.wilson(round(H["accuracy"] * H["n_test"]), H["n_test"])
    st.caption(f"Hold-out accuracy 95% CI: {lo:.1%} – {hi:.1%} (n = {H['n_test']}) — wide, hence cross-validation is the headline number.")
    c1, c2, c3 = st.columns(3)
    with c1:
        fig = px.imshow(H["cm"], text_auto=True, x=["Pred No", "Pred Yes"], y=["Actual No", "Actual Yes"], color_continuous_scale="Blues", title="Confusion matrix")
        st.plotly_chart(style(fig, 340), width="stretch")
    with c2:
        fig = go.Figure(go.Scatter(x=H["pr_r"], y=H["pr_p"], mode="lines", line=dict(color=BLUE, width=3)))
        fig.update_layout(title=f"Precision-Recall (AP = {H['pr_auc']:.3f})", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(style(fig, 340), width="stretch")
    with c3:
        cal = M["calibration"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Perfect"))
        fig.add_trace(go.Scatter(x=cal["Predicted"], y=cal["Observed"], mode="lines+markers", marker=dict(size=cal["N"].clip(upper=100) / 6 + 5), line=dict(color=BLUE), name="Model"))
        fig.update_layout(title="Calibration (out-of-fold)", xaxis_title="Predicted probability", yaxis_title="Observed click rate")
        st.plotly_chart(style(fig, 340), width="stretch")

    st.subheader("What drives predictions?")
    c1, c2 = st.columns(2)
    with c1:
        pi = M["perm_importance"]
        fig = go.Figure(go.Bar(x=pi["Importance"], y=pi["Feature"], orientation="h", error_x=dict(type="data", array=pi["Std"]), marker_color=BLUE))
        fig.update_layout(title="Permutation importance (drop in ROC-AUC)")
        st.plotly_chart(style(fig, 320), width="stretch")
    with c2:
        od = M["odds"]
        st.markdown("**Logistic regression odds ratios** (per +1 standard deviation)")
        st.dataframe(od.style.format({"Odds ratio per +1 SD": "{:.1f}×"}), width="stretch", hide_index=True)
        st.caption(f"1 SD ≈ {full[TIME].std():.1f} min of time and ≈ {full[SAL].std():,.0f} of salary. Each extra SD multiplies the odds of clicking by roughly 9–11×.")
    callout("Time on site and salary matter about equally. Neither can be dropped without losing accuracy.")

    st.subheader("Would more data help? (learning curve)")
    lc = M["learning"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lc["Train size"], y=lc["Train"], name="Train", line=dict(color=GREY)))
    fig.add_trace(go.Scatter(x=lc["Train size"], y=lc["CV"], name="Cross-val", line=dict(color=BLUE),
                             error_y=dict(type="data", array=lc["CV std"])))
    fig.update_layout(title="ROC-AUC vs training-set size", xaxis_title="Training samples", yaxis_title="ROC-AUC")
    st.plotly_chart(style(fig, 360), width="stretch")
    callout("Train and validation curves have converged: the model is limited by the information in the two features, not by sample size — collecting more rows of the same fields will not raise accuracy much.")

# ================================================================== 8. PREDICT
elif page.startswith("8"):
    st.title("Predict a user")
    final = M["final"]
    c1, c2 = st.columns([1, 2])
    with c1:
        time = st.slider("Time on site (min)", 0.0, 65.0, 35.0, 0.5)
        salary = st.slider("Salary", 0, 100000, 55000, 1000)
        thr = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                        help="Lower = catch more clickers (higher recall, more wasted impressions). Higher = stricter targeting (higher precision).")
        x = pd.DataFrame([[time, salary]], columns=BASE_FEATURES)
        p = float(final.predict_proba(x)[0, 1])
        st.markdown("### " + ("✅ Likely to click" if p >= thr else "❌ Unlikely to click"))
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=BLUE),
                                                threshold=dict(line=dict(color=RED, width=4), value=thr * 100),
                                                steps=[dict(range=[0, thr * 100], color="#F0F2F5"), dict(range=[thr * 100, 100], color="#DCEBFF")]),
                                     title={"text": "Probability of click"}))
        st.plotly_chart(style(fig, 260), width="stretch")
        pt, ps = (full[TIME] < time).mean(), (full[SAL] < salary).mean()
        st.caption(f"This user is above {pt:.0%} of users on time and {ps:.0%} on salary.")
        if time > full[TIME].max() * 1.02 or salary > full[SAL].max():
            st.warning("Outside the range seen in training data — extrapolation, treat with caution.")
    with c2:
        gx = np.linspace(0, 65, 90); gy = np.linspace(0, 105000, 90)
        XX, YY = np.meshgrid(gx, gy)
        Z = final.predict_proba(pd.DataFrame({TIME: XX.ravel(), SAL: YY.ravel()}))[:, 1].reshape(XX.shape)
        fig = go.Figure()
        fig.add_trace(go.Contour(x=gx, y=gy, z=Z, colorscale="RdBu", zmin=0, zmax=1, opacity=.55,
                                 contours=dict(coloring="heatmap", start=0, end=1, size=.1),
                                 colorbar=dict(title="P(click)"), hoverinfo="skip"))
        for lab, g in full.groupby("Clicked Text"):
            fig.add_trace(go.Scatter(x=g[TIME], y=g[SAL], mode="markers", name=f"Clicked: {lab}",
                                     marker=dict(size=5, color="#1B365D" if lab == "Yes" else "#7A7F87", opacity=.8)))
        fig.add_trace(go.Scatter(x=[time], y=[salary], mode="markers", name="This user",
                                 marker=dict(size=20, color="gold", symbol="star", line=dict(width=2, color="black"))))
        fig.update_layout(title="Model probability surface + training users", xaxis_title=TIME, yaxis_title=SAL)
        st.plotly_chart(style(fig, 560), width="stretch")

    st.subheader("What-if: sensitivity")
    c1, c2 = st.columns(2)
    for col, var, rng, fixed in [(c1, TIME, np.linspace(0, 65, 60), salary), (c2, SAL, np.linspace(0, 100000, 60), time)]:
        grid = pd.DataFrame({TIME: rng if var == TIME else fixed, SAL: rng if var == SAL else fixed})
        pr = final.predict_proba(grid)[:, 1]
        fig = go.Figure(go.Scatter(x=rng, y=pr, line=dict(color=BLUE, width=3)))
        fig.add_hline(y=thr, line_dash="dash", line_color=RED)
        cur = time if var == TIME else salary
        fig.add_vline(x=cur, line_dash="dot", line_color="grey")
        fig.update_layout(title=f"P(click) as {var} changes (other held at current)", yaxis_tickformat=".0%", yaxis_range=[0, 1])
        col.plotly_chart(style(fig, 300), width="stretch")

    st.subheader("Threshold trade-off on the whole dataset")
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    oof = cross_val_predict(core.mk_models()[M["best_name"]], full[BASE_FEATURES], full[TARGET],
                            cv=StratifiedKFold(5, shuffle=True, random_state=core.SEED), method="predict_proba")[:, 1]
    ths = np.linspace(.05, .95, 19); pr_, rc_, ac_ = [], [], []
    from sklearn.metrics import precision_score, recall_score, accuracy_score
    for t_ in ths:
        pp = (oof >= t_).astype(int)
        pr_.append(precision_score(full[TARGET], pp, zero_division=0)); rc_.append(recall_score(full[TARGET], pp)); ac_.append(accuracy_score(full[TARGET], pp))
    fig = go.Figure()
    for n, v, col in [("Precision", pr_, GREEN), ("Recall", rc_, RED), ("Accuracy", ac_, BLUE)]:
        fig.add_trace(go.Scatter(x=ths, y=v, name=n, line=dict(color=col, width=3)))
    fig.add_vline(x=thr, line_dash="dot", line_color="grey")
    fig.update_layout(title="Precision / recall / accuracy vs threshold (out-of-fold)", xaxis_title="Threshold")
    st.plotly_chart(style(fig, 340), width="stretch")

# ================================================================== 9. BATCH
elif page.startswith("9"):
    st.title("Batch scoring")
    st.write("Upload a CSV with columns **Time Spent on Site** and **Salary**. You get back a click probability and prediction for every row.")
    sample = pd.DataFrame({TIME: [20, 35, 50], SAL: [30000, 55000, 85000]})
    st.download_button("Download a template CSV", sample.to_csv(index=False), "template.csv")
    up = st.file_uploader("CSV file", type="csv")
    thr = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05)
    if up is not None:
        try:
            new = pd.read_csv(up, encoding="ISO-8859-1")
            miss = [c for c in BASE_FEATURES if c not in new.columns]
            if miss:
                st.error(f"Missing columns: {miss}")
            else:
                new = new.copy()
                bad = new[BASE_FEATURES].isna().any(axis=1) | (new[BASE_FEATURES] < 0).any(axis=1)
                if bad.any():
                    st.warning(f"{int(bad.sum())} rows have missing/negative values and were skipped.")
                ok = new[~bad].copy()
                ok["Click Probability"] = M["final"].predict_proba(ok[BASE_FEATURES])[:, 1].round(4)
                ok["Prediction"] = np.where(ok["Click Probability"] >= thr, "Click", "No click")
                c = st.columns(3)
                c[0].metric("Rows scored", len(ok)); c[1].metric("Predicted clickers", int((ok["Prediction"] == "Click").sum()))
                c[2].metric("Avg probability", f"{ok['Click Probability'].mean():.1%}")
                st.dataframe(ok, width="stretch")
                st.plotly_chart(style(px.histogram(ok, x="Click Probability", nbins=20, color_discrete_sequence=[BLUE], title="Distribution of predicted probabilities")), width="stretch")
                st.download_button("Download scored CSV", ok.to_csv(index=False), "scored.csv")
        except Exception as e:
            st.error(f"Could not read the file: {e}")

st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit · scikit-learn · Plotly")
