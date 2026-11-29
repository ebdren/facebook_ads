"""Data loading, feature engineering and modelling for the Facebook Ads project."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
import pycountry_convert as pc

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_validate,
                                     cross_val_predict, train_test_split, learning_curve)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
TIME, SAL, TARGET = "Time Spent on Site", "Salary", "Clicked"
BASE_FEATURES = [TIME, SAL]
ENG_FEATURES = [TIME, SAL, "Salary per Minute", "Time x Salary (z)"]

_MANUAL = {
    "Sint Maarten": "North America", "Timor-Leste": "Asia", "Reunion": "Africa",
    "United States Minor Outlying Islands": "Oceania", "Heard Island and Mcdonald Islands": "Antarctica",
    "Congo (Brazzaville)": "Africa", "Virgin Islands, United States": "North America",
    "French Southern Territories": "Antarctica", "Saint Vincent and The Grenadines": "North America",
    "Western Sahara": "Africa", "United Kingdom (Great Britain)": "Europe",
    "South Georgia and The South Sandwich Islands": "Antarctica", "Antarctica": "Antarctica",
    "Korea, South": "Asia",
}


def _continent(country: str) -> str:
    if country in _MANUAL:
        return _MANUAL[country]
    try:
        a2 = pc.country_name_to_country_alpha2(country)
        return pc.convert_continent_code_to_continent_name(pc.country_alpha2_to_continent_code(a2))
    except Exception:
        return "Other"


def load_raw(path="facebook_ads.csv") -> pd.DataFrame:
    return pd.read_csv(path, encoding="ISO-8859-1")


def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["Clicked Text"] = df[TARGET].map({0: "No", 1: "Yes"})
    df["Email TLD"] = df["emails"].str.rsplit(".", n=1).str[-1].str.lower()
    df["Email Domain"] = df["emails"].str.split("@").str[1].str.lower()
    df["Continent"] = df["Country"].map(_continent)
    df["Salary per Minute"] = df[SAL] / df[TIME].clip(lower=1)
    df["Time x Salary (z)"] = ((df[TIME] - df[TIME].mean()) / df[TIME].std()) * \
                              ((df[SAL] - df[SAL].mean()) / df[SAL].std())
    df["Time Band"] = pd.cut(df[TIME], [0, 20, 30, 40, 50, 100], labels=["<20", "20-30", "30-40", "40-50", "50+"])
    df["Salary Band"] = pd.cut(df[SAL], [-1, 30000, 45000, 60000, 75000, 1e9],
                               labels=["<30k", "30-45k", "45-60k", "60-75k", "75k+"])
    df["Time Quartile"] = pd.qcut(df[TIME], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    df["Salary Quartile"] = pd.qcut(df[SAL], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    df["Segment"] = np.select(
        [(df[TIME] >= df[TIME].median()) & (df[SAL] >= df[SAL].median()),
         (df[TIME] >= df[TIME].median()) & (df[SAL] < df[SAL].median()),
         (df[TIME] < df[TIME].median()) & (df[SAL] >= df[SAL].median())],
        ["High time / High salary", "High time / Low salary", "Low time / High salary"],
        default="Low time / Low salary")
    # flags for data quality (values pinned at a ceiling/floor are a sign of capping)
    df["Capped"] = (df[TIME] >= df[TIME].max()) | (df[SAL] >= df[SAL].max())
    return df


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in BASE_FEATURES:
        q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"Column": c, "Lower fence": lo, "Upper fence": hi,
                     "Outliers": int(((df[c] < lo) | (df[c] > hi)).sum()),
                     "Skew": df[c].skew(), "Kurtosis": df[c].kurt(),
                     "Shapiro p": stats.shapiro(df[c]).pvalue})
    return pd.DataFrame(rows)


def hypothesis_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y1, y0 = df[df[TARGET] == 1], df[df[TARGET] == 0]
    for c in BASE_FEATURES:
        t, p = stats.ttest_ind(y1[c], y0[c], equal_var=False)
        u, pu = stats.mannwhitneyu(y1[c], y0[c])
        sp = np.sqrt((y1[c].var() + y0[c].var()) / 2)
        d = (y1[c].mean() - y0[c].mean()) / sp
        rows.append({"Feature": c, "Test": "Welch t-test", "Statistic": t, "p-value": p,
                     "Effect size": f"Cohen's d = {d:.2f}", "Verdict": "Significant" if p < .05 else "Not significant"})
        rows.append({"Feature": c, "Test": "Mann-Whitney U", "Statistic": u, "p-value": pu,
                     "Effect size": f"AUC-like = {u/(len(y1)*len(y0)):.2f}",
                     "Verdict": "Significant" if pu < .05 else "Not significant"})
    for c in ["Continent", "Email TLD", "Country"]:
        ct = pd.crosstab(df[c], df[TARGET])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append({"Feature": c, "Test": "Chi-square", "Statistic": chi2, "p-value": p,
                     "Effect size": f"Cramer's V = {v:.2f}", "Verdict": "Significant" if p < .05 else "Not significant"})
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = p + z**2 / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return ((c - h) / d, (c + h) / d)


def mk_models():
    return {
        "Logistic Regression": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=1000))]),
        "SVM (RBF)": Pipeline([("s", StandardScaler()), ("m", SVC(probability=True, random_state=SEED))]),
        "KNN": Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=15))]),
        "Naive Bayes": Pipeline([("s", StandardScaler()), ("m", GaussianNB())]),
        "Decision Tree": Pipeline([("s", StandardScaler()), ("m", DecisionTreeClassifier(max_depth=4, random_state=SEED))]),
        "Random Forest": Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED))]),
        "Gradient Boosting": Pipeline([("s", StandardScaler()), ("m", GradientBoostingClassifier(max_depth=2, n_estimators=100, random_state=SEED))]),
    }


def run_modelling(df: pd.DataFrame) -> dict:
    """Train/evaluate everything once; the app caches this result."""
    y = df[TARGET].values
    out = {}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}

    # 1) Compare the 7 models on the 2 real features (repeated stratified CV = more reliable than one split)
    X = df[BASE_FEATURES]
    rows = []
    for name, m in mk_models().items():
        r = cross_validate(m, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"Model": name}
        for k in scoring:
            row[k] = r[f"test_{k}"].mean(); row[k + "_std"] = r[f"test_{k}"].std()
        rows.append(row)
    res = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    out["comparison"] = res

    # 2) Feature-set ablation with Logistic Regression: do extra features help, or just add noise?
    abl = []
    lr = mk_models()["Logistic Regression"]
    sets = {"Time + Salary (baseline)": X,
            "+ engineered (Salary/min, interaction)": df[ENG_FEATURES],
            "+ Continent (one-hot)": pd.concat([X, pd.get_dummies(df["Continent"], dtype=float)], axis=1),
            "+ Email TLD (one-hot)": pd.concat([X, pd.get_dummies(df["Email TLD"], dtype=float)], axis=1)}
    for name, Xs in sets.items():
        r = cross_validate(lr, Xs, y, cv=cv, scoring=scoring, n_jobs=-1)
        abl.append({"Feature set": name, "n features": Xs.shape[1], "Accuracy": r["test_accuracy"].mean(),
                    "ROC-AUC": r["test_roc_auc"].mean(), "ROC-AUC std": r["test_roc_auc"].std()})
    out["ablation"] = pd.DataFrame(abl)

    # 3) Final model = best by CV ROC-AUC among simple models; held-out test set for honest reporting
    best_name = res.iloc[0]["Model"]
    out["best_name"] = best_name
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    best = clone(mk_models()[best_name]).fit(Xtr, ytr)
    p = best.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int)
    fpr, tpr, _ = roc_curve(yte, p); pr_p, pr_r, _ = precision_recall_curve(yte, p)
    out["holdout"] = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
                      "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
                      "roc_auc": roc_auc_score(yte, p), "pr_auc": average_precision_score(yte, p),
                      "brier": brier_score_loss(yte, p), "n_test": len(yte),
                      "cm": confusion_matrix(yte, pred), "fpr": fpr, "tpr": tpr, "pr_p": pr_p, "pr_r": pr_r}

    # 4) ROC curves for all models from out-of-fold predictions
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    roc = {}
    for name, m in mk_models().items():
        oof = cross_val_predict(m, X, y, cv=skf, method="predict_proba")[:, 1]
        f, t, _ = roc_curve(y, oof); roc[name] = (f, t, roc_auc_score(y, oof))
    out["roc"] = roc

    # 5) Final model refit on all data for the app + permutation importance + coefficients
    final = clone(mk_models()[best_name]).fit(X, y)
    out["final"] = final
    pi = permutation_importance(final, X, y, n_repeats=30, random_state=SEED, scoring="roc_auc")
    out["perm_importance"] = pd.DataFrame({"Feature": BASE_FEATURES, "Importance": pi.importances_mean,
                                           "Std": pi.importances_std}).sort_values("Importance")
    lr_final = mk_models()["Logistic Regression"].fit(X, y)
    coef = lr_final.named_steps["m"].coef_[0]
    out["odds"] = pd.DataFrame({"Feature": BASE_FEATURES, "Odds ratio per +1 SD": np.exp(coef)})
    out["lr_final"] = lr_final

    # 6) Learning curve (is more data going to help?)
    sizes, trs, tes = learning_curve(clone(mk_models()[best_name]), X, y, cv=skf,
                                     train_sizes=np.linspace(.15, 1, 8), scoring="roc_auc", n_jobs=-1)
    out["learning"] = pd.DataFrame({"Train size": sizes, "Train": trs.mean(1), "CV": tes.mean(1), "CV std": tes.std(1)})

    # 7) Calibration (reliability) table from out-of-fold probabilities
    oof = cross_val_predict(clone(mk_models()[best_name]), X, y, cv=skf, method="predict_proba")[:, 1]
    bins = pd.cut(oof, np.linspace(0, 1, 11), include_lowest=True)
    cal = pd.DataFrame({"p": oof, "y": y, "bin": bins}).groupby("bin", observed=True).agg(
        Predicted=("p", "mean"), Observed=("y", "mean"), N=("y", "size")).reset_index(drop=True)
    out["calibration"] = cal
    return out
