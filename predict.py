import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

ID = "project_id"
LABELS = ["hours_spent", "log_hours", "hours_bucket"]
CAP = 140.7
MIN_HOURS = 0.1

ORDINALS = {
    "author_prior_projects": ["0", "1-2", "3-5", "6+"],
    "author_account_age_years": ["<1", "1-2", "3-5", "6+"],
}
CATS = ["commit_cadence", "primary_language", "framework", "hosting_type", "project_category"]
BOOLS = [
    "uses_game_engine", "has_tests", "has_ci_config", "has_dockerfile", "has_backend",
    "has_database", "has_custom_art", "readme_has_install_instructions", "has_license",
    "has_docs_folder", "url_is_live", "is_mobile_responsive", "has_custom_domain",
    "is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial", "is_forked_from_template",
]
_TF = {"true": 1.0, "yes": 1.0, "1": 1.0, "false": 0.0, "no": 0.0, "0": 0.0}

# Blend weights (log space). Filled in from `python predict.py --cv`.
WEIGHTS = {"lgb": 0.28, "cat6": 0.14, "et": 0.24, "ridge": 0.11, "mlp": 0.23}

# Iteration counts picked from early-stopping CV (lr noted per model).
N_LGB, N_CAT, N_XGB = 450, 900, 500
SEEDS_FINAL = (0, 1, 2)
SEED_BASE = 100                   # CV fold seeds start here (override with --seed-base)


# ----------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------
def _div(a, b):
    return a / b.where(b > 0)


def _to_float_bool(s):
    if s.dtype == bool:
        return s.astype(float)
    return s.astype("string").str.strip().str.lower().map(_TF).astype(float)


def clean(df):
    df = df.copy()
    for c, order in ORDINALS.items():
        if c in df:
            m = {v: float(i) for i, v in enumerate(order)}
            df[c] = df[c].astype("string").str.strip().map(m).astype(float)
    for c in BOOLS:
        if c in df:
            df[c] = _to_float_bool(df[c])
    for c in CATS:
        if c in df:
            df[c] = df[c].astype("string").fillna("missing").astype(str)
    return df


def engineer(df):
    d = clean(df)

    def g(c):
        return pd.to_numeric(d[c], errors="coerce").astype(float) if c in d else pd.Series(np.nan, index=d.index)

    f = pd.DataFrame(index=d.index)
    raw_cols = [c for c in d.columns if c not in LABELS + [ID]]
    for c in raw_cols:
        f[c] = d[c]
    for c in CATS:                      # guarantee the columns exist
        if c not in f:
            f[c] = "missing"

    nc, ad, sp = g("num_commits"), g("active_commit_days"), g("project_span_days")
    loc, la, ld = g("lines_of_code"), g("lines_added_total"), g("lines_deleted_total")
    nf, p1 = g("num_source_files"), g("pct_code_in_first_commit")

    f["commits_per_active_day"] = _div(nc, ad)
    f["span_per_active_day"] = _div(sp, ad)
    f["active_day_ratio"] = _div(ad, sp.clip(lower=1))
    f["loc_per_commit"] = _div(loc, nc)
    f["loc_per_active_day"] = _div(loc, ad)
    f["added_per_active_day"] = _div(la, ad)
    f["loc_per_file"] = _div(loc, nf)
    f["net_lines"] = la - ld
    f["rewrite_volume"] = np.minimum(la, ld)

    f["commits_after_upload"] = nc * (1 - p1)
    f["active_days_after_upload"] = ad * (1 - p1)
    f["loc_after_first_commit"] = loc * (1 - p1)
    f["upload_flag"] = (p1 > 0.9).astype(float).where(p1.notna())
    f["single_day_flag"] = (ad <= 1).astype(float).where(ad.notna())

    assets = [c for c in ["num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files"] if c in d]
    f["asset_files_total"] = d[assets].sum(axis=1, min_count=1) if assets else np.nan
    f["asset_kinds"] = (d[assets].fillna(0) > 0).sum(axis=1) if assets else np.nan
    f["asset_mb_per_file"] = _div(g("asset_size_mb"), f["asset_files_total"])
    f["readme_richness"] = (g("readme_word_count") + 20 * g("readme_num_headings")
                            + 30 * g("readme_num_images") + 20 * g("readme_num_code_blocks"))

    f["n_missing"] = d[raw_cols].isna().sum(axis=1)
    f["has_git"] = nc.notna().astype(float)
    f["has_site_data"] = g("page_weight_kb").notna().astype(float)

    for c in ["num_commits", "active_commit_days", "project_span_days", "lines_of_code",
              "lines_added_total", "lines_deleted_total", "num_source_files",
              "max_lines_in_one_commit", "readme_word_count", "asset_size_mb"]:
        f["log_" + c] = np.log1p(g(c).clip(lower=0))

    f["max_commit_share"] = _div(g("max_lines_in_one_commit"), la)
    f["late_night_commits"] = g("pct_commits_late_night") * nc
    f["weekend_commits"] = g("pct_commits_weekend") * nc
    f["generic_commits"] = g("pct_generic_commit_msgs") * nc
    f["msg_effort"] = g("avg_commit_msg_length") * nc
    f["deps_per_kloc"] = _div(g("num_dependencies"), loc / 1000.0)
    f["tests_per_file"] = _div(g("num_test_files"), nf)

    # --- effort composites (user-suggested; CV showed a gain mainly for the linear member)
    def safe(a, b):
        return a / np.maximum(b, 1)
    na = g("num_commit_authors")
    f["log_effort_sum"] = np.log1p(ad) + np.log1p(nc) + np.log1p(la) + np.log1p(nf)
    f["sessions_x_size"] = np.log1p(ad) * np.log1p(safe(la, nc))
    f["effort_x_quality"] = f["log_effort_sum"] * (1 - g("pct_generic_commit_msgs"))
    f["active_days_per_author"] = safe(ad, na)
    f["is_team"] = (na > 1).astype(float).where(na.notna())
    f["span_ge_active"] = sp + 1 - ad
    f["first_commit_code"] = p1 * loc
    f["dir_depth_x_dirs"] = g("max_dir_depth") * np.log1p(g("num_directories"))
    f["comment_lines"] = g("comment_line_ratio") * loc

    return f.replace([np.inf, -np.inf], np.nan)


class Frames:
    """Fits the train-side encodings once and applies them identically to any rows."""

    def __init__(self, Xtr):
        self.cols = list(Xtr.columns)
        self.cats = [c for c in CATS if c in self.cols]
        self.levels = {c: sorted(Xtr[c].astype(str).unique()) for c in self.cats}
        num = Xtr.drop(columns=self.cats)
        self.num_cols = list(num.columns)
        self.medians = num.apply(pd.to_numeric, errors="coerce").median().fillna(0.0)
        self.ohe_cols = None
        self.ohe_cols = list(self.dense(Xtr).columns)

    def _align(self, X):
        X = X.copy()
        for c in self.cols:
            if c not in X:
                X[c] = np.nan if c not in self.cats else "missing"
        return X[self.cols]

    def raw(self, X):
        """For CatBoost: string cats + NaN numerics."""
        X = self._align(X)
        for c in self.cats:
            X[c] = X[c].astype(str)
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        return X

    def lgb(self, X):
        X = self.raw(X)
        for c in self.cats:
            X[c] = pd.Categorical(X[c], categories=self.levels[c])   # unseen level -> NaN
        return X

    def onehot(self, X):
        """Numeric with NaN kept + one-hot cats (for XGBoost)."""
        X = self.raw(X)
        out = X[self.num_cols].copy()
        for c in self.cats:
            for lv in self.levels[c]:
                out[f"{c}={lv}"] = (X[c] == lv).astype(float)
        return out

    def dense(self, X):
        """Median-imputed one-hot matrix (for ExtraTrees / Ridge)."""
        out = self.onehot(X)
        out[self.num_cols] = out[self.num_cols].fillna(self.medians)
        out = out.fillna(0.0)
        if self.ohe_cols is not None:
            out = out.reindex(columns=self.ohe_cols, fill_value=0.0)
        return out


# ----------------------------------------------------------------------------
# members
# ----------------------------------------------------------------------------
def fit_predict(name, fr, Xtr, ytr, Xte, seed):
    """Fit one member on (Xtr, ytr) and return log1p predictions for Xte."""
    if name == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=N_LGB, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                              cat_smooth=20, random_state=seed, verbose=-1, n_jobs=-1)
        m.fit(fr.lgb(Xtr), ytr)
        return m.predict(fr.lgb(Xte))
    if name in ("cat6", "cat4"):
        import catboost as cb
        m = cb.CatBoostRegressor(iterations=N_CAT, learning_rate=0.04, depth=6 if name == "cat6" else 4,
                                 l2_leaf_reg=5, random_seed=seed, verbose=False, cat_features=fr.cats,
                                 thread_count=-1, allow_writing_files=False)
        m.fit(fr.raw(Xtr), ytr)
        return m.predict(fr.raw(Xte))
    if name == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=N_XGB, learning_rate=0.03, max_depth=4, min_child_weight=8,
                             subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist",
                             random_state=seed, n_jobs=-1)
        m.fit(fr.onehot(Xtr), ytr)
        return m.predict(fr.onehot(Xte))
    if name == "et":
        from sklearn.ensemble import ExtraTreesRegressor
        m = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5,
                                random_state=seed, n_jobs=-1)
        m.fit(fr.dense(Xtr), ytr)
        return m.predict(fr.dense(Xte))
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        A, B = fr.dense(Xtr), fr.dense(Xte)
        skewed = [c for c in A.columns if A[c].min() >= 0 and A[c].skew() > 2]
        A, B = A.copy(), B.copy()
        A[skewed] = np.log1p(A[skewed])
        B[skewed] = np.log1p(B[skewed].clip(lower=0))
        sc = StandardScaler().fit(A)
        m = Ridge(alpha=300.0).fit(sc.transform(A), ytr)
        return m.predict(sc.transform(B))
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        A, B = fr.dense(Xtr), fr.dense(Xte)
        skewed = [c for c in A.columns if A[c].min() >= 0 and A[c].skew() > 2]
        A, B = A.copy(), B.copy()
        A[skewed] = np.log1p(A[skewed])
        B[skewed] = np.log1p(B[skewed].clip(lower=0))
        sc = StandardScaler().fit(A)
        A, B = np.clip(sc.transform(A), -6, 6), np.clip(sc.transform(B), -6, 6)
        outs = [MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1.0, learning_rate_init=1e-3, max_iter=400,
                             early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                             random_state=seed * 100 + k).fit(A, ytr).predict(B) for k in range(5)]
        return np.mean(outs, axis=0)
    raise ValueError(name)


# cat4 and xgb are still implemented in fit_predict but get ~0 weight in CV, so they are not run
MEMBERS = ["lgb", "cat6", "et", "ridge", "mlp"]
DETERMINISTIC = {"ridge"}          # no point averaging seeds


def predict_members(Xtr, ytr, Xte, seeds, members=MEMBERS, verbose=False):
    fr = Frames(Xtr)
    out = {}
    for name in members:
        try:
            ss = seeds[:1] if name in DETERMINISTIC else seeds
            out[name] = np.mean([fit_predict(name, fr, Xtr, ytr, Xte, s) for s in ss], axis=0)
            if verbose:
                print(f"    fitted {name}", flush=True)
        except Exception as e:                                   # keep going if one library is missing
            print(f"  [warn] member {name} skipped: {type(e).__name__}: {e}", file=sys.stderr)
    return out


def blend(preds, weights=None):
    weights = weights or WEIGHTS
    use = {k: weights[k] for k in preds if weights.get(k, 0) > 0}
    if not use:
        use = {k: 1.0 for k in preds}
    tot = sum(use.values())
    return sum(use[k] / tot * preds[k] for k in use)


def to_hours(log_pred):
    return np.clip(np.expm1(log_pred), MIN_HOURS, CAP)


# ----------------------------------------------------------------------------
# CV mode
# ----------------------------------------------------------------------------
def run_cv(train_path, repeats, folds):
    from scipy.optimize import nnls
    from sklearn.model_selection import StratifiedKFold
    df = pd.read_csv(train_path)
    y = np.log1p(df["hours_spent"].values)
    X = engineer(df)
    strat = df["hours_bucket"] if "hours_bucket" in df else pd.qcut(y, 4, labels=False)
    oofs = {m: np.zeros((repeats, len(df))) for m in MEMBERS}
    for r in range(repeats):
        for k, (tr, va) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=SEED_BASE + r).split(X, strat)):
            p = predict_members(X.iloc[tr], y[tr], X.iloc[va], seeds=(r,))
            for m, v in p.items():
                oofs[m][r, va] = v
            print(f"  repeat {r + 1}/{repeats} fold {k + 1}/{folds} done", flush=True)
    rm = lambda a: float(np.sqrt(((a - y) ** 2).mean()))
    print("\nMember OOF RMSLE (mean over repeats):")
    for m in MEMBERS:
        print(f"  {m:6s} {np.mean([rm(oofs[m][r]) for r in range(repeats)]):.4f}")
    A = np.stack([np.concatenate(oofs[m]) for m in MEMBERS], axis=1)
    t = np.tile(y, repeats)
    w, _ = nnls(A, t)
    w = w / w.sum()
    print("\nNNLS weights:", {m: round(float(x), 3) for m, x in zip(MEMBERS, w)})
    mean_blend = np.mean([rm(np.mean([oofs[m][r] for m in MEMBERS], axis=0)) for r in range(repeats)])
    nnls_blend = np.mean([rm(sum(w[i] * oofs[m][r] for i, m in enumerate(MEMBERS))) for r in range(repeats)])
    cur = np.mean([rm(blend({m: oofs[m][r] for m in MEMBERS})) for r in range(repeats)])
    print(f"\nPlain average of members : {mean_blend:.4f}")
    print(f"NNLS-weighted blend      : {nnls_blend:.4f}  (optimistic: weights fit on the same OOF)")
    print(f"Current WEIGHTS in file  : {cur:.4f}")
    print(f"Constant-prediction baseline ~ {y.std():.4f}")
    return oofs


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train", nargs="?", default=None)
    ap.add_argument("test", nargs="?", default=None)
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=100)
    a = ap.parse_args()
    globals()["SEED_BASE"] = a.seed_base

    def find(p, default):
        for cand in ([p] if p else []) + [default, os.path.join(HERE, default)]:
            if cand and os.path.exists(cand):
                return cand
        return None

    train_path = find(a.train, "train.csv")
    if train_path is None:
        sys.exit("train.csv not found")
    if a.cv:
        run_cv(train_path, a.repeats, a.folds)
        return
    test_path = find(a.test, "test.csv")
    if test_path is None:
        sys.exit("test.csv not found")

    tr = pd.read_csv(train_path)
    te = pd.read_csv(test_path)
    y = np.log1p(tr["hours_spent"].values)
    p = predict_members(engineer(tr), y, engineer(te), seeds=SEEDS_FINAL, verbose=True)
    hours = to_hours(blend(p))
    ids = te[ID] if ID in te else pd.RangeIndex(len(te))
    sub = pd.DataFrame({ID: ids, "hours_spent": hours})
    # grader looks next to predict.py; also drop a copy in the working directory if that differs
    outs = [a.output] if a.output else [os.path.join(HERE, "predictions.csv"), "predictions.csv"]
    outs = list(dict.fromkeys(os.path.abspath(p) for p in outs))
    for p_out in outs:
        sub.to_csv(p_out, index=False)
    print(f"wrote {len(hours)} predictions -> {', '.join(outs)}  "
          f"(min {hours.min():.2f}, median {np.median(hours):.2f}, max {hours.max():.2f})")


if __name__ == "__main__":
    main()
