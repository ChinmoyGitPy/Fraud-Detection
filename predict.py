
import argparse
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_log_error
from sklearn.ensemble import HistGradientBoostingRegressor
import catboost as cb
import lightgbm as lgb
import xgboost as xgb
warnings.filterwarnings('ignore')
LEAK_SUBSTR = ['log_hours', 'hours_bucket', 'hours_spent_log', 'target', 'label', 'actual_hours', 'hours_log']
def load_and_filter(df, target_hint='hours_spent', max_nan_frac=0.95):
    print(f'  raw shape: {df.shape}')
    target = None
    if target_hint in df.columns:
        target = target_hint
    else:
        for c in df.columns:
            if c.lower() in ('hours_spent', 'log_hours', 'hours'):
                target = c
                break
    if target is None:
        raise ValueError(f'Cannot find target ({target_hint!r} and variants)')
    print(f'  target column: {target!r}')
    leak_cols = [c for c in df.columns if c != target and any(k in c.lower() for k in LEAK_SUBSTR)]
    if leak_cols:
        print(f'  dropping {len(leak_cols)} leak-suspected cols: {leak_cols}')
        df = df.drop(columns=leak_cols)
    id_like = [c for c in df.columns if c != target and df[c].dtype == 'object' and df[c].nunique(dropna=True) > 0.9 * len(df)]
    if id_like:
        print(f'  dropping {len(id_like)} ID-like columns')
        df = df.drop(columns=id_like)
    nan_frac = df.isna().mean()
    too_na = nan_frac[nan_frac > max_nan_frac].index.tolist()
    if too_na:
        print(f'  dropping {len(too_na)} cols with >{max_nan_frac*100:.0f}% NaN')
        df = df.drop(columns=too_na)
    nunique = df.nunique(dropna=True)
    const = nunique[nunique <= 1].index.tolist()
    if const:
        print(f'  dropping {len(const)} constant columns')
        df = df.drop(columns=const)
    dup_cols = df.columns[df.T.duplicated(keep='first')].tolist()
    if dup_cols:
        print(f'  dropping {len(dup_cols)} exact-duplicate columns')
        df = df.drop(columns=dup_cols)
    print(f'  filtered shape: {df.shape}')
    return df, target
def parse_columns(df, target):
    bool_cols, cat_cols, drop_cols = [], [], []
    for c in list(df.columns):
        if c == target:
            continue
        s = df[c]
        if s.dtype == 'object':
            vals = s.dropna().astype(str).str.lower().unique()
            if len(vals) <= 2 and set(vals).issubset({'true', 'false'}):
                df[c] = s.astype(str).str.lower().map({'true': 1, 'false': 0}).astype('float32')
                bool_cols.append(c)
            else:
                if s.nunique(dropna=True) <= 2000:
                    df[c] = s.fillna('unknown').astype('category')
                    cat_cols.append(c)
                else:
                    drop_cols.append(c)
        elif s.dtype == bool:
            df[c] = s.astype('float32')
            bool_cols.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            df[c] = s.astype('float32')
        else:
            drop_cols.append(c)
    if drop_cols:
        print(f'  dropping {len(drop_cols)} unparseable cols: {drop_cols[:5]}')
        df = df.drop(columns=drop_cols)
    print(f'  parsed: numeric≈{len(df.columns)-len(bool_cols)-len(cat_cols)-(target in df.columns)}, bool={len(bool_cols)}, cat={len(cat_cols)}')
    return df, bool_cols, cat_cols
def engineer_features(df):
    df = df.copy()
    new_cols = []
    def safe_add(name, fn):
        try:
            v = fn()
            if v is not None and np.isfinite(v).any():
                df[name] = v
                new_cols.append(name)
        except Exception:
            pass
    has = lambda c: c in df.columns
    div = lambda a, b: df[a] / (df[b] + 1.0)
    if has('num_commits') and has('project_span_days'):
        safe_add('commits_per_day', lambda: div('num_commits', 'project_span_days'))
    if has('num_commits') and has('active_commit_days'):
        safe_add('commits_per_active_day', lambda: div('num_commits', 'active_commit_days'))
    if has('lines_of_code') and has('num_source_files'):
        safe_add('loc_per_file', lambda: div('lines_of_code', 'num_source_files'))
    if has('lines_of_code') and has('num_directories'):
        safe_add('loc_per_dir', lambda: div('lines_of_code', 'num_directories'))
    if has('num_test_files') and has('num_source_files'):
        safe_add('test_ratio', lambda: div('num_test_files', 'num_source_files'))
    if has('num_commit_authors') and has('num_commits'):
        safe_add('commits_per_author', lambda: div('num_commits', 'num_commit_authors'))
    if has('lines_added_total') and has('lines_deleted_total'):
        safe_add('total_lines_changed', lambda: df['lines_added_total'] + df['lines_deleted_total'])
        safe_add('net_lines', lambda: df['lines_added_total'] - df['lines_deleted_total'])
    if has('stars') and has('author_account_age_years'):
        safe_add('stars_per_year', lambda: div('stars', 'author_account_age_years'))
    if has('asset_size_mb') and has('lines_of_code'):
        safe_add('asset_per_loc', lambda: div('asset_size_mb', 'lines_of_code'))
    if has('avg_commit_msg_length') and has('pct_generic_commit_msgs'):
        safe_add('engagement_score', lambda: df['avg_commit_msg_length'] * (1 - df['pct_generic_commit_msgs']))
    if has('num_commits') and has('active_commit_days') and has('project_span_days'):
        safe_add('commit_intensity', lambda: (df['num_commits'] * df['active_commit_days']) / (df['project_span_days'] + 1))
    if has('lines_of_code') and has('active_commit_days'):
        safe_add('lines_per_active_day', lambda: df['lines_of_code'] / (df['active_commit_days'] + 1))
    if has('lines_of_code') and has('pct_code_in_first_commit'):
        safe_add('dump_signal', lambda: df['lines_of_code'] * df['pct_code_in_first_commit'])
    if has('num_commits') and has('pct_code_in_first_commit'):
        safe_add('iteration_ratio', lambda: df['num_commits'] / (df['pct_code_in_first_commit'] * 100 + 1))
    if has('readme_word_count') and has('readme_num_headings'):
        safe_add('doc_thoroughness', lambda: np.log1p(df['readme_word_count']) * df['readme_num_headings'])
    if has('num_source_files') and has('max_dir_depth'):
        safe_add('structural_complexity', lambda: df['num_source_files'] * df['max_dir_depth'])
    if has('lines_of_code') and has('num_source_files') and has('num_directories'):
        safe_add('feature_density', lambda: df['lines_of_code'] / (df['num_source_files'] * df['num_directories'] + 1))
    if has('pct_commits_weekend'):
        safe_add('weekend_warrior', lambda: (df['pct_commits_weekend'] > 0.5).astype('float32'))
    if has('pct_commits_late_night'):
        safe_add('night_owl', lambda: (df['pct_commits_late_night'] > 0.5).astype('float32'))
    for c in list(df.columns):
        if c in new_cols:
            continue
        try:
            s = df[c]
            if pd.api.types.is_numeric_dtype(s) and s.dropna().min() >= 0 and s.dropna().max() > 1e4:
                df[f'log1p_{c}'] = np.log1p(s.clip(lower=0))
                new_cols.append(f'log1p_{c}')
        except Exception:
            continue
    print(f'  +{len(new_cols)} engineered features')
    return df
def target_encode_fold(X_t, X_v, y_t, cat_cols, smooth=20):
    global_mean = float(y_t.mean())
    X_t_enc, X_v_enc = X_t.copy(), X_v.copy()
    for c in cat_cols:
        if c not in X_t.columns:
            continue
        df_t = pd.DataFrame({c: X_t[c].astype(str).values, 'y': y_t.values})
        stats = df_t.groupby(c)['y'].agg(['mean', 'count'])
        stats['enc'] = (stats['mean'] * stats['count'] + global_mean * smooth) / (stats['count'] + smooth)
        enc_map = stats['enc'].to_dict()
        X_t_enc[c] = X_t[c].astype(str).map(enc_map).fillna(global_mean).astype('float32')
        X_v_enc[c] = X_v[c].astype(str).map(enc_map).fillna(global_mean).astype('float32')
    return X_t_enc, X_v_enc
def select_top_features(X, y, cat_cols, k=100, seed=42):
    if X.shape[1] <= k:
        return list(X.columns)
    print(f'  selecting top-{k} features from {X.shape[1]}...')
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, colsample_bytree=0.5, reg_lambda=1.0, random_state=seed, verbose=-1)
    m.fit(X, y)
    imp = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
    top = imp.head(k).index.tolist()
    forced = [c for c in cat_cols if c not in top]
    return top + forced
def prepare_views(X, cat_cols):
    X_cb = X.copy()
    for c in cat_cols:
        X_cb[c] = X_cb[c].astype(str)
    X_lgb = X.copy()
    for c in cat_cols:
        X_lgb[c] = X_lgb[c].astype(str).astype('category')
    X_str = X.copy()
    for c in cat_cols:
        X_str[c] = X_str[c].astype(str)
    return {'catboost': X_cb, 'lightgbm': X_lgb, 'xgboost': X_str, 'hgb': X_str}
def make_fitters(cat_cols):
    def catboost_fit(X_t, y_t, X_v, y_v):
        present = [c for c in cat_cols if c in X_t.columns]
        m = cb.CatBoostRegressor(iterations=3000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0, loss_function='RMSE', random_seed=42, verbose=False, early_stopping_rounds=100, cat_features=present)
        m.fit(X_t, y_t, eval_set=(X_v, y_v), use_best_model=True)
        return m
    def lgbm_fit(X_t, y_t, X_v, y_v):
        m = lgb.LGBMRegressor(n_estimators=4000, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=2.0, random_state=42, verbose=-1)
        m.fit(X_t, y_t, eval_set=[(X_v, y_v)], eval_metric='rmse', callbacks=[lgb.early_stopping(100, verbose=False)])
        return m
    def xgb_fit(X_t, y_t, X_v, y_v):
        m = xgb.XGBRegressor(n_estimators=4000, learning_rate=0.03, max_depth=5, min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, random_state=42, tree_method='hist', early_stopping_rounds=100, objective='reg:squarederror')
        m.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
        return m
    def hgb_fit(X_t, y_t, X_v, y_v):
        m = HistGradientBoostingRegressor(max_iter=2000, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=2.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=42)
        m.fit(X_t, y_t)
        return m
    return {'catboost': catboost_fit, 'lightgbm': lgbm_fit, 'xgboost': xgb_fit, 'hgb': hgb_fit}
def cv_and_predict(fit_fn, X, y, X_test, cat_cols, n_splits=5, seed=42, name='model'):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    test_preds = []
    for fold, (i_tr, i_va) in enumerate(kf.split(X)):
        X_t = X.iloc[i_tr].copy()
        X_v = X.iloc[i_va].copy()
        y_t, y_v = y.iloc[i_tr], y.iloc[i_va]
        nun = X_t.nunique(dropna=True)
        keep = nun[nun > 1].index
        X_t, X_v = X_t[keep], X_v[keep]
        allnan = X_t.columns[X_t.isna().all()].tolist()
        if allnan:
            X_t = X_t.drop(columns=allnan)
            X_v = X_v.drop(columns=allnan, errors='ignore')
        X_v = X_v[X_t.columns]
        X_te = None
        if name in ('xgboost', 'hgb') and cat_cols:
            X_t, X_v = target_encode_fold(X_t, X_v, y_t, cat_cols)
            if X_test is not None:
                X_te = X_test[X_t.columns].copy()
                _, X_te = target_encode_fold(X_t, X_te, y_t, cat_cols)
        elif X_test is not None:
            X_te = X_test[X_t.columns].copy()
        model = fit_fn(X_t, y_t, X_v, y_v)
        oof[i_va] = model.predict(X_v)
        if X_te is not None:
            test_preds.append(model.predict(X_te))
        print(f'    [{name}] fold {fold+1}/{n_splits}: RMSLE={np.sqrt(mean_squared_error(y_v, oof[i_va])):.4f}')
    oof_rmse = np.sqrt(mean_squared_error(y, oof))
    test_pred = np.mean(test_preds, axis=0) if test_preds else None
    print(f'  [{name}] OOF RMSLE: {oof_rmse:.4f}\n')
    return oof, test_pred, oof_rmse
def blend_weights(oofs, y):
    rmses = {k: np.sqrt(mean_squared_error(y, v)) for k, v in oofs.items()}
    inv = {k: 1.0 / (v ** 2 + 1e-9) for k, v in rmses.items()}
    s = sum(inv.values())
    return {k: v / s for k, v in inv.items()}, rmses
def run_eda(df, target):
    from scipy.stats import spearmanr
    y = np.log1p(df[target].astype(float).clip(lower=0))
    print('\n' + '=' * 60 + '\nEDA\n' + '=' * 60)
    print(f'  target {target!r}: min={df[target].min():.3f}  max={df[target].max():.3f}  median={df[target].median():.3f}')
    print(f'  log1p: mean={y.mean():.3f}  std={y.std():.3f}  RMSLE ceiling≈{y.std():.3f}')
    corr_rows = []
    for c in df.columns:
        if c == target:
            continue
        try:
            s = df[c]
            if s.dtype.name == 'category':
                s = s.cat.codes
            if not pd.api.types.is_numeric_dtype(s):
                continue
            s = s.astype(float).replace([np.inf, -np.inf], np.nan)
            if s.notna().sum() < 50 or s.nunique() < 2:
                continue
            rho, _ = spearmanr(s.fillna(s.median()), y)
            if np.isfinite(rho):
                corr_rows.append((c, rho, abs(rho)))
        except Exception:
            continue
    corr = pd.DataFrame(corr_rows, columns=['col', 'rho', 'abs_rho'])
    corr = corr.sort_values('abs_rho', ascending=False)
    print(f'\n  Top 25 by |Spearman ρ| with log1p(hours):')
    for _, r in corr.head(25).iterrows():
        flag = '  ⚠ possible leak' if r.abs_rho > 0.85 else ''
        print(f'    {r.col:50s}  ρ={r.rho:+.4f}{flag}')
    print('=' * 60 + '\n')
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('train', nargs='?', default='train.csv')
    ap.add_argument('test', nargs='?', default=None)
    ap.add_argument('-o', '--output', default='predictions.csv')
    ap.add_argument('--oof-output', default='oof_predictions.csv')
    ap.add_argument('--target', default='hours_spent')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--top-k', type=int, default=100)
    ap.add_argument('--eda', action='store_true')
    args = ap.parse_args()
    train_path = args.train
    if not os.path.exists(train_path):
        here = os.path.dirname(os.path.abspath(__file__))
        train_path = os.path.join(here, 'train.csv')
    if not os.path.exists(train_path):
        raise FileNotFoundError(f'Cannot find {args.train!r} or train.csv')
    test_path = args.test
    if test_path is None and os.path.exists('test.csv'):
        test_path = 'test.csv'
    elif test_path is not None and not os.path.exists(test_path):
        test_path = None
    print(f'Loading {train_path} ...')
    train_raw = pd.read_csv(train_path, na_values=['', 'NA', 'NaN', 'null', 'None'])
    test_raw = None
    test_project_ids = None
    if test_path is not None:
        print(f'Loading {test_path} ...')
        test_raw = pd.read_csv(test_path, na_values=['', 'NA', 'NaN', 'null', 'None'])
        if 'project_id' in test_raw.columns:
            test_project_ids = test_raw['project_id'].values.copy()
    n_train = len(train_raw)
    n_test = len(test_raw) if test_raw is not None else 0
    if test_raw is not None:
        full = pd.concat([train_raw, test_raw], ignore_index=True)
    else:
        full = train_raw.copy()
    full, target = load_and_filter(full, target_hint=args.target)
    full, _, _ = parse_columns(full, target)
    train_mask = pd.Series(False, index=full.index)
    train_mask.iloc[:n_train] = True
    test_mask = pd.Series(False, index=full.index)
    if n_test:
        test_mask.iloc[n_train:n_train + n_test] = True
    if args.eda:
        run_eda(full[train_mask].dropna(subset=[target]), target)
        return
    y = np.log1p(full.loc[train_mask, target].astype(float).clip(lower=0))
    y.index = range(len(y))
    full = full.drop(columns=[target])
    X_full = engineer_features(full)
    cat_cols = [c for c in X_full.columns if str(X_full[c].dtype) == 'category']
    X_train = X_full[train_mask.values].reset_index(drop=True)
    X_test = X_full[test_mask.values].reset_index(drop=True) if test_raw is not None else None
    print(f'  train: {X_train.shape}  test: {X_test.shape if X_test is not None else "none"}  (cat cols: {len(cat_cols)})')
    keep = select_top_features(X_train, y, cat_cols, k=args.top_k, seed=args.seed)
    X_train = X_train[keep]
    if X_test is not None:
        X_test = X_test[keep]
    if X_test is not None:
        all_X = pd.concat([X_train, X_test], ignore_index=True)
        views = prepare_views(all_X, cat_cols)
        n_tr = len(X_train)
        views = {k: (v.iloc[:n_tr], v.iloc[n_tr:]) for k, v in views.items()}
    else:
        views = prepare_views(X_train, cat_cols)
        views = {k: (v, None) for k, v in views.items()}
    fitters = make_fitters(cat_cols)
    oofs, test_preds, rmses = {}, {}, {}
    for name in ['catboost', 'lightgbm', 'xgboost', 'hgb']:
        X_tr_view, X_te_view = views[name]
        oof, tp, rmse = cv_and_predict(fitters[name], X_tr_view, y, X_te_view, cat_cols, n_splits=args.folds, seed=args.seed, name=name)
        oofs[name], test_preds[name], rmses[name] = oof, tp, rmse
    weights, _ = blend_weights(oofs, y)
    print('Blend weights:')
    for k, w in weights.items():
        print(f'  {k:<10} weight={w:.3f}  OOF RMSLE={rmses[k]:.4f}')
    final_oof = sum(weights[k] * oofs[k] for k in weights)
    rmsle = root_mean_squared_log_error(np.expm1(y), np.expm1(final_oof).clip(0.1, 200))
    print(f'\n{"="*50}')
    print(f'FINAL OOF RMSLE (sklearn): {rmsle:.4f}')
    print(f'  vs. constant predictor:   0.9620')
    print(f'{"="*50}\n')
    oof_out = pd.DataFrame({
        'row_id': np.arange(len(y)),
        'true_log1p_hours': y.values,
        'pred_log1p_hours': final_oof,
        'true_hours': np.expm1(y).values,
        'pred_hours': np.expm1(final_oof).clip(0.1, 200),
    })
    oof_out.to_csv(args.oof_output, index=False)
    print(f'Wrote {len(oof_out)} OOF predictions → {args.oof_output}')
    if X_test is not None and test_project_ids is not None:
        final_test_log = sum(weights[k] * test_preds[k] for k in weights)
        final_test_hours = np.expm1(final_test_log).clip(0.1, 200)
        submission = pd.DataFrame({
            'project_id': test_project_ids,
            'hours_spent': final_test_hours,
        })
        submission.to_csv(args.output, index=False)
        print(f'Wrote {len(submission)} test predictions → {args.output}')
        print(f'  hours_spent: min={final_test_hours.min():.3f}  median={np.median(final_test_hours):.3f}  max={final_test_hours.max():.3f}')
    else:
        print('\nNo test.csv found — skipping submission (CV only).')
if __name__ == '__main__':
    main()
