"""Pilot feasibility checks for the GRACEnet/NATRES N2O machine-learning paper.

Quick, untuned calibration runs used to set realistic targets in the manuscript
framework (04_论文设计). These are NOT final manuscript results.

Usage (from the project folder):
    python scripts/pilot_feasibility.py                 # core checks
    python scripts/pilot_feasibility.py --thinning      # also run the sparse-sampling experiment

Requires: pandas, numpy, openpyxl, scikit-learn (>=1.2).
Outputs: results/pilot/*.csv and results/pilot/pilot_summary.json
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score, mean_squared_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "01_原始数据" / "natres.xlsx"
OUT = ROOT / "results" / "pilot"

WX = ["Temp Max degC", "Temp Min degC", "Precip mm/d", "P3", "P7", "P30", "Tmean", "T7", "FT14",
      "days_since_N", "last_N", "N30", "N90", "N365",
      "Latitude decimal deg", "Longitude decimal deg", "Elevation m", "MAP mm", "MAT degC", "doy", "cropg"]
STATIC = ["Latitude decimal deg", "Longitude decimal deg", "Elevation m", "MAP mm", "MAT degC"]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def islog(x):
    return np.sign(x) * np.expm1(np.abs(x))


def hgb_reg():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def crop_group(c):
    c = str(c).lower()
    for k, v in [("zea", "corn"), ("glycine", "soy"), ("tritic", "wheat"), ("hordeum", "barley"), ("pisum", "pea"),
                 ("medicago", "alfalfa"), ("panicum", "perennial"), ("miscanthus", "perennial"),
                 ("prairie", "perennial"), ("andropogon", "perennial"), ("range", "grass"), ("pasture", "grass"),
                 ("fallow", "fallow"), ("sorghum", "sorghum")]:
        if k in c:
            return v
    return "other"


def load():
    sheets = ["FieldSites", "WeatherDaily", "MgtAmendments", "MeasGHGFlux"]
    return pd.read_excel(XLSX, sheet_name=sheets, engine="openpyxl")


def weather_table(d):
    w = d["WeatherDaily"].copy()
    w["Date"] = pd.to_datetime(w["Weather Date"], errors="coerce").dt.normalize()
    for c in ["Temp Max degC", "Temp Min degC", "Precip mm/d"]:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w = w.groupby(["SiteID", "Date"])[["Temp Max degC", "Temp Min degC", "Precip mm/d"]].mean().reset_index()
    out = []
    for s, df in w.sort_values(["SiteID", "Date"]).groupby("SiteID"):
        df = df.set_index("Date").asfreq("D")
        df["SiteID"] = s
        p = df["Precip mm/d"]
        df["P3"] = p.rolling(3, min_periods=1).sum()
        df["P7"] = p.rolling(7, min_periods=1).sum()
        df["P30"] = p.rolling(30, min_periods=1).sum()
        tm = (df["Temp Max degC"] + df["Temp Min degC"]) / 2
        df["Tmean"] = tm
        df["T7"] = tm.rolling(7, min_periods=1).mean()
        df["FT14"] = ((df["Temp Min degC"] < 0) & (df["Temp Max degC"] > 0)).astype(float).rolling(14, min_periods=1).sum()
        out.append(df.reset_index())
    return pd.concat(out)


def n_events(d):
    a = d["MgtAmendments"].copy()
    a["Date"] = pd.to_datetime(a["Date"], errors="coerce").dt.normalize()
    a["N"] = pd.to_numeric(a["Total N Amount kgN/ha"], errors="coerce")
    return a[(a.N > 0) & a.Date.notna()]


def n_features(dates, ev):
    """Days since last N event and recent N loads for a sorted list of dates."""
    if ev is None:
        z = np.zeros(len(dates))
        return np.full(len(dates), np.nan), z, z, z, z
    ds, ln, n30, n90, n365 = [], [], [], [], []
    for t in dates:
        pr = ev[ev.Date <= t]
        dd = (t - pr.Date).dt.days
        ds.append(dd.iloc[-1] if len(pr) else np.nan)
        ln.append(pr.N.iloc[-1] if len(pr) else 0.0)
        n30.append(pr.N[dd <= 30].sum())
        n90.append(pr.N[dd <= 90].sum())
        n365.append(pr.N[dd <= 365].sum())
    return np.array(ds), np.array(ln), np.array(n30), np.array(n90), np.array(n365)


def build_eu_day(d):
    g = d["MeasGHGFlux"].copy()
    g["Date"] = pd.to_datetime(g["Date"], errors="coerce").dt.normalize()
    num = ["N2O gN/ha/d", "CO2 gC/ha/d", "CH4 gC/ha/d", "Air Temp degC", "Soil Temp degC", "Soil Moisture % vol"]
    for c in num:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    meas = g[(g["N2O Interp=0 Obs=1"] == 1) & g["N2O gN/ha/d"].notna()]
    agg = {c: "mean" for c in num}
    agg.update({"Crop": "first", "Treatment ID": "first"})
    e = meas.groupby(["SiteID", "Exp Unit ID", "Date"]).agg(agg).reset_index()
    w = weather_table(d)
    e = e.merge(w, on=["SiteID", "Date"], how="left")
    a = n_events(d)
    ev_eu = {k: v.sort_values("Date") for k, v in a.groupby(["SiteID", "Exp Unit ID"])}
    ev_tr = {k: v.sort_values("Date") for k, v in a.groupby(["SiteID", "Treatment ID"])}
    parts = []
    for (s, eu), df in e.groupby(["SiteID", "Exp Unit ID"]):
        df = df.sort_values("Date").copy()
        ev = ev_eu.get((s, eu))
        if ev is None:
            ev = ev_tr.get((s, df["Treatment ID"].iloc[0]))
        (df["days_since_N"], df["last_N"], df["N30"], df["N90"], df["N365"]) = n_features(df.Date, ev)
        parts.append(df)
    e = pd.concat(parts)
    fs = d["FieldSites"].replace([-999, -1], np.nan).groupby("SiteID")[STATIC].mean()
    e = e.merge(fs, left_on="SiteID", right_index=True, how="left")
    e["doy"] = e.Date.dt.dayofyear
    e["yr"] = e.Date.dt.year
    e["cropg"] = e.Crop.map(crop_group).astype("category").cat.codes
    return g, e.reset_index(drop=True)


def interpolation_check(g):
    rows = []
    gg = g[g["N2O gN/ha/d"].notna()]
    for (s, eu), df in gg.sort_values("Date").groupby(["SiteID", "Exp Unit ID"]):
        df = df.drop_duplicates("Date")
        o, i = df[df["N2O Interp=0 Obs=1"] == 1], df[df["N2O Interp=0 Obs=1"] == 0]
        if len(o) < 3 or len(i) < 3:
            continue
        lin = np.interp(i.Date.values.astype("int64"), o.Date.values.astype("int64"), o["N2O gN/ha/d"].values)
        rows.append((s, len(i), np.nanmedian(np.abs(lin - i["N2O gN/ha/d"].values))))
    return pd.DataFrame(rows, columns=["site", "n_interp", "median_abs_dev_vs_linear"]).groupby("site").agg(
        n_interp=("n_interp", "sum"), median_abs_dev_vs_linear=("median_abs_dev_vs_linear", "median"))


def loso_regression(e):
    y = e["N2O gN/ha/d"].values
    ys = slog(y)
    sites = e.SiteID.values
    pred = np.zeros(len(e))
    for s in np.unique(sites):
        tr = sites != s
        m = hgb_reg().fit(e.loc[tr, WX], ys[tr])
        pred[~tr] = m.predict(e.loc[~tr, WX])
    per = pd.DataFrame({"site": sites, "y": ys, "p": pred}).groupby("site").apply(lambda d_: r2_score(d_.y, d_.p))
    rnd = np.zeros(len(e))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(e):
        rnd[te] = hgb_reg().fit(e.iloc[tr][WX], ys[tr]).predict(e.iloc[te][WX])
    res = {"loso_pooled_R2_slog": r2_score(ys, pred), "loso_pooled_R2_raw": r2_score(y, islog(pred)),
           "loso_RMSE_raw": float(mean_squared_error(y, islog(pred)) ** 0.5),
           "loso_median_site_R2_slog": float(per.median()), "loso_sites_R2_gt0": int((per > 0).sum()),
           "random5fold_R2_slog": r2_score(ys, rnd)}
    return res, per.rename("loso_R2_slog"), pred


def hot_moments(e):
    med = e.groupby(["SiteID", "Exp Unit ID", "yr"])["N2O gN/ha/d"].transform("median")
    hot = ((e["N2O gN/ha/d"] >= 3 * med.clip(lower=0.5)) & (e["N2O gN/ha/d"] >= 5)).astype(int).values
    sites = e.SiteID.values
    pr = np.zeros(len(e))
    for s in np.unique(sites):
        tr = sites != s
        c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=0).fit(e.loc[tr, WX], hot[tr])
        pr[~tr] = c.predict_proba(e.loc[~tr, WX])[:, 1]
    per = pd.DataFrame({"s": sites, "h": hot, "p": pr}).groupby("s").apply(
        lambda d_: roc_auc_score(d_.h, d_.p) if d_.h.nunique() > 1 else np.nan)
    pos = e["N2O gN/ha/d"].clip(lower=0)
    n = e.groupby(["SiteID", "Exp Unit ID", "yr"])["N2O gN/ha/d"].transform("size")
    q90 = e.groupby(["SiteID", "Exp Unit ID", "yr"])["N2O gN/ha/d"].transform(lambda x: x.quantile(0.9))
    ok = n >= 20
    top = (e["N2O gN/ha/d"] >= q90) & ok
    ds = e.days_since_N
    trig = np.select([(ds >= 0) & (ds <= 30),
                      (e.FT14 >= 3) & e.doy.isin(list(range(1, 152)) + list(range(305, 367))),
                      e.P7 >= 20], ["post_N_30d", "freeze_thaw_season", "wetting_P7_ge_20mm"], "other")
    res = {"hot_rate": float(hot.mean()), "hot_share_of_flux": float(pos[hot == 1].sum() / pos.sum()),
           "top10pct_days_share_of_flux": float(pos[top].sum() / pos[ok].sum()),
           "n_EU_years_ge20obs": int(e[ok].groupby(["SiteID", "Exp Unit ID", "yr"]).ngroups),
           "loso_hot_AUC": roc_auc_score(hot, pr), "loso_hot_AP": average_precision_score(hot, pr),
           "loso_hot_median_site_AUC": float(per.median()), "sites_AUC_gt0.7": int((per > 0.7).sum()),
           "hot_trigger_shares": pd.Series(trig[hot == 1]).value_counts(normalize=True).round(3).to_dict()}
    return res, per.rename("loso_hot_AUC")


def event_counts(d, e):
    a = n_events(d)
    ev = a.groupby(["SiteID", "Exp Unit ID", "Date"]).agg(N=("N", "sum")).reset_index()
    ge = e.groupby(["SiteID", "Exp Unit ID"])
    keep = []
    for r in ev.itertuples(index=False):
        try:
            sub = ge.get_group((r.SiteID, r[1]))
        except KeyError:
            continue
        w = sub[(sub.Date >= r.Date - pd.Timedelta(days=3)) & (sub.Date <= r.Date + pd.Timedelta(days=42))]
        if len(w) >= 4 and (w.Date.max() - w.Date.min()).days >= 21:
            keep.append((r.SiteID, r[1]))
    k = pd.DataFrame(keep, columns=["site", "eu"])
    a["yr"] = a.Date.dt.year
    ny = a.groupby(["SiteID", "Exp Unit ID", "yr"]).N.sum()
    eu = e.groupby(["SiteID", "Exp Unit ID", "yr"]).agg(n=("Date", "size"), span=("Date", lambda x: (x.max() - x.min()).days),
                                                         crop=("cropg", "first"))
    eu = eu[(eu.n >= 15) & (eu.span >= 120)].join(ny.rename("N"), how="left")
    eu["N"] = eu.N.fillna(0)
    pairs, strata = 0, 0
    for _, df in eu.reset_index().groupby(["SiteID", "yr", "crop"]):
        f, z = (df.N > 0).sum(), (df.N == 0).sum()
        if f and z:
            pairs += f
            strata += 1
    return {"fert_events_with_post_window": len(k), "event_sites": int(k.site.nunique()), "event_EUs": int(k.eu.nunique()),
            "fert_EU_years_with_zeroN_control": int(pairs), "control_strata": int(strata)}


def location_groups(e, km=50.0):
    """Research-location clusters: single-linkage on site coordinates with a 50-km cut."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    xy = e.groupby("SiteID")[["Latitude decimal deg", "Longitude decimal deg"]].first()
    lat, lon = np.radians(xy.iloc[:, 0].values), np.radians(xy.iloc[:, 1].values)

    def hav(u, v):
        dlat, dlon = v[0] - u[0], v[1] - u[1]
        a = np.sin(dlat / 2) ** 2 + np.cos(u[0]) * np.cos(v[0]) * np.sin(dlon / 2) ** 2
        return 6371.0 * 2 * np.arcsin(np.sqrt(a))

    lab = fcluster(linkage(pdist(np.c_[lat, lon], hav), "single"), km, "distance")
    return e.SiteID.map(dict(zip(xy.index, lab))).values, pd.Series(lab, index=xy.index, name="location")


def leave_location_out(e, loc):
    ys = slog(e["N2O gN/ha/d"].values)
    med = e.groupby(["SiteID", "Exp Unit ID", "yr"])["N2O gN/ha/d"].transform("median")
    hot = ((e["N2O gN/ha/d"] >= 3 * med.clip(lower=0.5)) & (e["N2O gN/ha/d"] >= 5)).astype(int).values
    p, ph = np.zeros(len(e)), np.zeros(len(e))
    for l in np.unique(loc):
        tr = loc != l
        p[~tr] = hgb_reg().fit(e.loc[tr, WX], ys[tr]).predict(e.loc[~tr, WX])
        ph[~tr] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                                 l2_regularization=1.0, random_state=0).fit(e.loc[tr, WX], hot[tr]).predict_proba(e.loc[~tr, WX])[:, 1]
    return {"n_locations": int(len(np.unique(loc))), "lolo_pooled_R2_slog": r2_score(ys, p), "lolo_hot_AUC": roc_auc_score(hot, ph)}


def annual_ef_vs_ipcc(d, e, loc):
    """Fertilized-minus-zero-N-control EF over the measured season; compared with IPCC Tier 1 defaults."""
    a = n_events(d)
    a["yr"] = a.Date.dt.year

    def src(t):
        t = str(t).lower()
        if any(k in t for k in ["esn", "superu", "agrotain", "n fusion"]):
            return "EEF"
        if any(k in t for k in ["manure", "litter", "compost", "urine", "feces"]):
            return "organic"
        return "synthetic"

    a["src"] = a["Amend Type"].map(src)
    ny = a.groupby(["SiteID", "Exp Unit ID", "yr"]).agg(N=("N", "sum"), src=("src", lambda x: x.value_counts().index[0]))
    e = e.assign(loc=loc)
    rows = []
    for (s, eu, y), df in e.groupby(["SiteID", "Exp Unit ID", "yr"]):
        df = df.sort_values("Date")
        t = (df.Date - df.Date.min()).dt.days.values
        if len(df) < 15 or t.max() < 120:
            continue
        rows.append((s, eu, y, np.trapezoid(df["N2O gN/ha/d"].values, t) / 1000, df.cropg.iloc[0], df["MAP mm"].iloc[0],
                     df["MAT degC"].iloc[0], df["Precip mm/d"].sum(), df.Tmean.mean(), t.max(), df["loc"].iloc[0]))
    Y = pd.DataFrame(rows, columns=["SiteID", "Exp Unit ID", "yr", "cum", "crop", "MAP", "MAT", "Psum", "Tm", "span", "loc"])
    Y = Y.set_index(["SiteID", "Exp Unit ID", "yr"]).join(ny, how="left").reset_index()
    Y["N"] = Y.N.fillna(0)
    out = []
    for _, df in Y.groupby(["SiteID", "yr", "crop"]):
        c, f = df[df.N == 0], df[df.N > 0]
        if len(c) and len(f):
            f = f.assign(EF=(f.cum - c.cum.mean()) / f.N)
            out.append(f)
    E = pd.concat(out).reset_index(drop=True)
    ipcc19 = np.where(E.MAP >= 700, np.where(E.src == "organic", 0.006, 0.016), 0.005)  # wet/dry split approximated by MAP
    X = pd.get_dummies(E[["N", "MAP", "MAT", "Psum", "Tm", "span", "crop", "src"]], columns=["src"]).astype(float)
    pred = np.zeros(len(E))
    for l in E["loc"].unique():
        tr = (E["loc"] != l).values
        pred[~tr] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
                                                  l2_regularization=1.0, random_state=0).fit(X[tr], E.EF[tr]).predict(X[~tr])
    res = {"EF_pairs": len(E), "EF_sites": int(E.SiteID.nunique()), "EF_locations": int(E["loc"].nunique()),
           "EF_median": float(E.EF.median()), "EF_mean": float(E.EF.mean())}
    for k, v in [("IPCC2006_1pct", 0.01), ("IPCC2019_disagg_MAPproxy", ipcc19), ("GBDT_LOLO", pred),
                 ("network_median", E.EF.median())]:
        err = np.abs(E.EF - v)
        res[f"EF_MAE_{k}"] = float(err.mean())
        res[f"EF_medianAE_{k}"] = float(err.median())
    return res


def thinning(e, w, d, ks=(6, 10, 15, 20, 30), reps=20):
    """Sparse-sampling experiment on dense EU-years: linear interpolation vs model-assisted gap-filling."""
    a = n_events(d)
    ev_eu = {k: v.sort_values("Date") for k, v in a.groupby(["SiteID", "Exp Unit ID"])}
    ev_tr = {k: v.sort_values("Date") for k, v in a.groupby(["SiteID", "Treatment ID"])}
    ys_all = slog(e["N2O gN/ha/d"].values)
    grp = e.groupby(["SiteID", "Exp Unit ID", "yr"]).agg(n=("Date", "size"), span=("Date", lambda x: (x.max() - x.min()).days))
    dense = grp[(grp.n >= 60) & (grp.span >= 150)].reset_index()
    wi = w.set_index(["SiteID", "Date"])
    models = {s: hgb_reg().fit(e.loc[e.SiteID != s, WX], ys_all[(e.SiteID != s).values]) for s in dense.SiteID.unique()}
    rng = np.random.default_rng(0)
    rows = []
    for r in dense.itertuples(index=False):
        sub = e[(e.SiteID == r.SiteID) & (e["Exp Unit ID"] == r[1]) & (e.yr == r.yr)].sort_values("Date")
        days = pd.date_range(sub.Date.min(), sub.Date.max(), freq="D")
        f = wi.loc[r.SiteID].reindex(days)
        ev = ev_eu.get((r.SiteID, r[1]))
        if ev is None:
            ev = ev_tr.get((r.SiteID, sub["Treatment ID"].iloc[0]))
        (f["days_since_N"], f["last_N"], f["N30"], f["N90"], f["N365"]) = n_features(days, ev)
        for c in STATIC:
            f[c] = sub[c].iloc[0]
        f["doy"], f["cropg"] = days.dayofyear, sub["cropg"].iloc[0]
        plog = models[r.SiteID].predict(f[WX])
        yv, t, td = sub["N2O gN/ha/d"].values, sub.Date.values.astype("int64"), days.values.astype("int64")
        ref = np.interp(td, t, yv).sum()
        for k in ks:
            for _ in range(reps):
                idx = np.unique(np.r_[0, np.sort(rng.choice(len(sub), k, replace=False)), len(sub) - 1])
                lin = np.interp(td, t[idx], yv[idx]).sum()
                res = slog(yv[idx]) - np.interp(t[idx], td, plog)
                ma = islog(plog + np.interp(td, t[idx], res)).sum()
                rows.append((r.SiteID, k, ref, lin, ma))
    R = pd.DataFrame(rows, columns=["site", "k", "ref", "linear", "model_assisted"])
    for c in ["linear", "model_assisted"]:
        R["APE_" + c] = (R[c] - R.ref).abs() / R.ref.abs() * 100
    return R.groupby("k")[["APE_linear", "APE_model_assisted"]].agg(["median", lambda x: x.quantile(0.9)]).round(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinning", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    g, e = build_eu_day(d)
    summary = {"n_measured_N2O_rows": int(((g["N2O Interp=0 Obs=1"] == 1) & g["N2O gN/ha/d"].notna()).sum()),
               "n_EU_days": len(e), "n_sites": int(e.SiteID.nunique()), "n_EUs": int(e.groupby(["SiteID", "Exp Unit ID"]).ngroups)}
    interpolation_check(g).to_csv(OUT / "interpolation_vs_linear_by_site.csv")
    reg, per_r2, _ = loso_regression(e)
    hot, per_auc = hot_moments(e)
    summary.update(reg)
    summary.update(hot)
    summary.update(event_counts(d, e))
    loc, loc_table = location_groups(e)
    loc_table.to_csv(OUT / "site_location_clusters.csv")
    summary.update(leave_location_out(e, loc))
    summary.update(annual_ef_vs_ipcc(d, e, loc))
    floor = e[e.SiteID.isin(["MNMOFS", "MNMOCC"])].groupby("SiteID")["N2O gN/ha/d"].agg(
        min="min", share_at_min=lambda x: float(np.isclose(x, x.min()).mean()))
    summary["morris_floor_values"] = floor.round(3).to_dict(orient="index")
    pd.concat([per_r2, per_auc], axis=1).round(3).to_csv(OUT / "loso_per_site_metrics.csv")
    if args.thinning:
        thinning(e, weather_table(d), d).to_csv(OUT / "sparse_sampling_budget_error.csv")
    with open(OUT / "pilot_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=float)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
