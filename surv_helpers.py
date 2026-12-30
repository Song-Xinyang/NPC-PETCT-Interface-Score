# -*- coding: utf-8 -*-
"""Self-contained survival, ROC, DeLong, calibration and DerSimonian-Laird meta-analysis utilities."""
import math
import numpy as np
from scipy import optimize, stats


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def delong_auc_ci_and_p(y, p1, p2=None):
    y = np.asarray(y, int)
    order = np.argsort(-y)
    m = int((y == 1).sum()); n = len(y) - m
    if p2 is None:
        arr = np.asarray([p1], float)[:, order]
        tx = _midrank(arr[0, :m]); ty = _midrank(arr[0, m:]); tz = _midrank(arr[0])
        auc = float(tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n)
        v01 = (tz[:m] - tx) / n; v10 = 1.0 - (tz[m:] - ty) / m
        var = float(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
        se = math.sqrt(max(var, 1e-12))
        return auc, max(0.0, auc - 1.95996 * se), min(1.0, auc + 1.95996 * se), se
    arr = np.asarray([p1, p2], float)[:, order]
    tx = np.vstack([_midrank(arr[0, :m]), _midrank(arr[1, :m])])
    ty = np.vstack([_midrank(arr[0, m:]), _midrank(arr[1, m:])])
    tz = np.vstack([_midrank(arr[0]), _midrank(arr[1])])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = float(aucs[1] - aucs[0])
    se = math.sqrt(max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 1e-12))
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(diff) / se)))
    return diff, diff - 1.95996 * se, diff + 1.95996 * se, pval


def logistic_calibration_stats(y, probs):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(probs, float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    res_c = optimize.minimize(lambda a: -np.sum(y * (a[0] + lp) - np.logaddexp(0.0, a[0] + lp)), [0.0], method="BFGS")
    res_s = optimize.minimize(lambda b: -np.sum(y * (b[0] + b[1] * lp) - np.logaddexp(0.0, b[0] + b[1] * lp)), [0.0, 1.0], method="BFGS")
    oe = float(y.sum() / max(p.sum(), 1e-8))
    brier = float(np.mean((y - p) ** 2))
    return {"slope": float(res_s.x[1]), "citl": float(res_c.x[0]), "oe": oe, "brier": brier}


def harrell_c_index(times, events, scores):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    ev_idx = np.where(e == 1)[0]
    if len(ev_idx) == 0:
        return 0.5
    num, den = 0.0, 0.0
    for i in ev_idx:
        comp = (t > t[i]) | ((t == t[i]) & (e == 0))
        if np.any(comp):
            sj = s[comp]
            den += float(len(sj))
            num += float(np.sum(s[i] > sj) + 0.5 * np.sum(s[i] == sj))
        ties = (t == t[i]) & (e == 1) & (np.arange(len(t)) > i)
        if np.any(ties):
            sj = s[ties]
            den += float(len(sj))
            num += 0.5 * float(len(sj))
    return float(num / max(den, 1.0))


def km_censoring_survival(times, events):
    t = np.asarray(times, dtype=np.float64)
    c_ev = (np.asarray(events, dtype=np.int32) == 0).astype(np.int32)
    uniq_t = np.sort(np.unique(t[c_ev == 1]))
    g_t = np.ones(len(uniq_t) + 1, dtype=np.float64)
    t_grid = np.concatenate([[0.0], uniq_t])
    cur = 1.0
    for idx, ut in enumerate(uniq_t, 1):
        n_risk = float(np.sum(t >= ut))
        d_cens = float(np.sum((t == ut) & (c_ev == 1)))
        if n_risk > 0:
            cur *= max(1.0 - d_cens / n_risk, 0.05)
        g_t[idx] = cur

    def eval_g(query_t, left_limit=False):
        q = np.asarray(query_t, dtype=np.float64)
        side = "left" if left_limit else "right"
        pos = np.clip(np.searchsorted(t_grid, q, side=side) - 1, 0, len(g_t) - 1)
        return g_t[pos]

    return eval_g


def ipcw_auc_at_landmark(times, events, scores, landmark_m=36.0):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    cases = (t <= landmark_m) & (e == 1)
    ctrls = t > landmark_m
    if cases.sum() < 2 or ctrls.sum() < 2:
        return np.nan
    eval_g = km_censoring_survival(t, e)
    w_case = 1.0 / np.maximum(eval_g(t[cases], left_limit=True), 0.05)
    w_ctrl = np.full(int(ctrls.sum()), 1.0 / max(float(eval_g(landmark_m, left_limit=False)), 0.05))
    cmp = (s[cases][:, None] > s[ctrls][None, :]) + 0.5 * (s[cases][:, None] == s[ctrls][None, :])
    weights = w_case[:, None] * w_ctrl[None, :]
    return float(np.sum(cmp * weights) / np.sum(weights))


def bootstrap_cindex_comparison(times, events, s_target, s_ref=None, n_boot=2000, seed=2026):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    st = np.asarray(s_target, dtype=np.float64)
    c_t = harrell_c_index(t, e, st)
    rng = np.random.RandomState(seed)
    ev_idx = np.where(e == 1)[0]
    ne_idx = np.where(e == 0)[0]
    if s_ref is None:
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            bi = np.concatenate([rng.choice(ev_idx, len(ev_idx), replace=True), rng.choice(ne_idx, len(ne_idx), replace=True)])
            boots[b] = harrell_c_index(t[bi], e[bi], st[bi])
        se = float(np.std(boots, ddof=1))
        return c_t, max(0.0, c_t - 1.959964 * se), min(1.0, c_t + 1.959964 * se), se
    sr = np.asarray(s_ref, dtype=np.float64)
    c_r = harrell_c_index(t, e, sr)
    diff = c_t - c_r
    d_boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bi = np.concatenate([rng.choice(ev_idx, len(ev_idx), replace=True), rng.choice(ne_idx, len(ne_idx), replace=True)])
        d_boots[b] = harrell_c_index(t[bi], e[bi], st[bi]) - harrell_c_index(t[bi], e[bi], sr[bi])
    se = max(float(np.std(d_boots, ddof=1)), 1e-12)
    pval = float(2.0 * stats.norm.sf(abs(diff) / se))
    return c_t, c_r, diff, diff - 1.959964 * se, diff + 1.959964 * se, pval


def bootstrap_auc3y_comparison(times, events, s_target, s_ref=None, lm=36.0, n_boot=2000, seed=2026):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    st = np.asarray(s_target, dtype=np.float64)
    a_t = ipcw_auc_at_landmark(t, e, st, lm)
    rng = np.random.RandomState(seed)
    ev_idx = np.where(e == 1)[0]
    ne_idx = np.where(e == 0)[0]
    if s_ref is None:
        boots = []
        for _ in range(n_boot):
            bi = np.concatenate([rng.choice(ev_idx, len(ev_idx), replace=True), rng.choice(ne_idx, len(ne_idx), replace=True)])
            v = ipcw_auc_at_landmark(t[bi], e[bi], st[bi], lm)
            if np.isfinite(v):
                boots.append(v)
        se = float(np.std(boots, ddof=1))
        return a_t, max(0.0, a_t - 1.959964 * se), min(1.0, a_t + 1.959964 * se)
    sr = np.asarray(s_ref, dtype=np.float64)
    a_r = ipcw_auc_at_landmark(t, e, sr, lm)
    diff = a_t - a_r
    d_boots = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(ev_idx, len(ev_idx), replace=True), rng.choice(ne_idx, len(ne_idx), replace=True)])
        v1 = ipcw_auc_at_landmark(t[bi], e[bi], st[bi], lm)
        v0 = ipcw_auc_at_landmark(t[bi], e[bi], sr[bi], lm)
        if np.isfinite(v1) and np.isfinite(v0):
            d_boots.append(v1 - v0)
    se = max(float(np.std(d_boots, ddof=1)), 1e-12)
    pval = float(2.0 * stats.norm.sf(abs(diff) / se))
    return a_t, a_r, diff, diff - 1.959964 * se, diff + 1.959964 * se, pval


def km_rate_at(times, events, t0=36.0):
    t = np.asarray(times, float); e = np.asarray(events, int)
    ut = np.sort(np.unique(t[(e == 1) & (t <= t0)]))
    s, var_g = 1.0, 0.0
    for u in ut:
        nr = float((t >= u).sum()); de = float(((t == u) & (e == 1)).sum())
        if nr > 0 and de > 0:
            s *= (1.0 - de / nr)
            var_g += de / (nr * (nr - de)) if nr > de else 1.0 / max(nr, 1.0)
    se = s * math.sqrt(var_g) if s > 0 else 0.0
    return float(s), float(max(0.0, s - 1.95996 * se)), float(min(1.0, s + 1.95996 * se))


def logrank_p(times, events, groups):
    t = np.asarray(times, float); e = np.asarray(events, int)
    u_vals = list(dict.fromkeys(groups))
    g = (np.asarray(groups) == u_vals[-1]).astype(int)
    ut = np.sort(np.unique(t[e == 1]))
    O1, E1, V = 0.0, 0.0, 0.0
    for u in ut:
        r_all = t >= u; r1 = r_all & (g == 1)
        n = float(r_all.sum()); n1 = float(r1.sum())
        d = float(((t == u) & (e == 1)).sum()); d1 = float(((t == u) & (e == 1) & (g == 1)).sum())
        if n > 1:
            O1 += d1
            E1 += d * (n1 / n)
            V += (n1 * (n - n1) * d * (n - d)) / (n * n * (n - 1.0))
    z = (O1 - E1) / math.sqrt(max(V, 1e-12))
    return float(2.0 * stats.norm.sf(abs(z)))


def univar_cox_hr(times, events, x_col):
    t = np.asarray(times, float); e = np.asarray(events, int); x = np.asarray(x_col, float)
    ord_i = np.argsort(-t, kind="mergesort")
    ts, es, xs = t[ord_i], e[ord_i], x[ord_i]
    lp_r = np.zeros(len(ts), int)
    i = 0
    while i < len(ts):
        j = i
        while j + 1 < len(ts) and ts[j + 1] == ts[i]:
            j += 1
        lp_r[i : j + 1] = j
        i = j + 1
    ev = es == 1

    def nll(b):
        eta = xs * b[0]
        me = np.max(eta)
        cw = np.cumsum(np.exp(eta - me))
        return float(-np.sum(eta[ev] - (np.log(np.maximum(cw[lp_r[ev]], 1e-30)) + me)))

    res = optimize.minimize(nll, [0.0], method="BFGS")
    b0 = float(res.x[0])
    eps = 1e-4
    h2 = (nll([b0 + eps]) - 2.0 * nll([b0]) + nll([b0 - eps])) / (eps * eps)
    se = 1.0 / math.sqrt(max(h2, 1e-12))
    pval = float(2.0 * stats.norm.sf(abs(b0) / se))
    return float(np.exp(b0)), float(np.exp(b0 - 1.95996 * se)), float(np.exp(b0 + 1.95996 * se)), pval


def random_effects_meta(ests, ses):
    """DerSimonian-Laird random-effects meta-analysis returning (pooled, lo, hi, i2_pct)."""
    y = np.asarray(ests, float)
    v = np.maximum(np.asarray(ses, float) ** 2, 1e-8)
    w = 1.0 / v
    k = len(y)
    mu_fe = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * ((y - mu_fe) ** 2)))
    c_denom = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - (k - 1.0)) / max(c_denom, 1e-12)) if k > 1 else 0.0
    i2 = max(0.0, 100.0 * (Q - (k - 1.0)) / max(Q, 1e-12)) if (k > 1 and Q > k - 1.0) else 0.0
    wr = 1.0 / (v + tau2)
    mu_re = float(np.sum(wr * y) / np.sum(wr))
    se_re = math.sqrt(1.0 / float(np.sum(wr)))
    return mu_re, max(0.0, mu_re - 1.95996 * se_re), min(1.0, mu_re + 1.95996 * se_re), i2
