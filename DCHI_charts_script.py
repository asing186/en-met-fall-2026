#!/usr/bin/env python3
"""Charts + a sturdier before/after test for the Maryland data-center LST project.
Run from the folder that contains output/ :  python 03_charts.py
Needs: pandas numpy matplotlib   (statsmodels optional)
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("output"); FIG = OUT / "charts"; FIG.mkdir(exist_ok=True)
CORE, BG = "0-300m", "2000-3000m"
RINGS = ["0-300m", "300-1000m", "1000-2000m"]
MIN_SCENES = 3          # don't plot/rank a site with fewer warm scenes than this

sc = pd.read_csv(OUT / "scene_level.csv", parse_dates=["date", "con_date", "op_date"])
sites = pd.read_csv(OUT / "sites.csv", parse_dates=["con_date", "op_date"])
ev = pd.read_csv(OUT / "event_summary.csv")

# ---- "operating" window per site: only scenes after the facility exists -------------
# (cross_section_summary.csv averages ALL 2013+ scenes, including pre-construction ones)
def operating_start(r):
    if pd.notna(r.op_date) and pd.notna(r.con_date): return max(r.op_date, r.con_date)
    if pd.notna(r.op_date): return r.op_date
    return r.con_date           # NaT -> built before imagery; use everything
sc["start"] = sc.apply(operating_start, axis=1)
op = sc[sc["start"].isna() | (sc["date"] >= sc["start"])]
op = op[op["date"] >= "2013-01-01"]          # one sensor family (Landsat 8/9)

# ---------- 1. site ranking: operating-era 0-300 m minus 2-3 km --------------------
g = (op.groupby(["site_id", "label", "cluster_id", "design"])
       .agg(d=(f"d_bg_{CORE}", "mean"), sd=(f"d_bg_{CORE}", "std"), n=(f"d_bg_{CORE}", "count"))
       .reset_index().query("n >= @MIN_SCENES").sort_values("d"))
g["se"] = g.sd / np.sqrt(g.n)
fig, ax = plt.subplots(figsize=(8, 0.28 * len(g) + 1.5))
colors = g.design.map({"before_after": "#d95f02", "cross_sectional": "#1b9e77"})
ax.barh(g.site_id, g.d, xerr=1.96 * g.se, color=colors, alpha=.85, capsize=2)
ax.axvline(0, color="k", lw=.6); ax.set_xlabel("Warm-season LST: 0-300 m minus 2-3 km (°C), operating era")
ax.set_title("Core-vs-background surface temperature by data center")
for i, n in enumerate(g.n): ax.text(ax.get_xlim()[1], i, f" n={n}", va="center", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "1_site_ranking.png", dpi=150); plt.close(fig)

# ---------- 2. distance-decay profile ----------------------------------------------
prof = op.groupby("site_id")[[f"d_bg_{r}" for r in RINGS]].mean().dropna(how="all")
fig, ax = plt.subplots(figsize=(6, 4))
for _, row in prof.iterrows(): ax.plot(RINGS, row.values, color="grey", alpha=.3, lw=1)
ax.plot(RINGS, prof.median().values, color="k", lw=3, marker="o", label="median of sites")
ax.axhline(0, color="k", lw=.5); ax.set_ylabel("°C above same-site 2-3 km ring"); ax.legend()
ax.set_title("Does temperature fall off with distance?")
fig.tight_layout(); fig.savefig(FIG / "2_distance_decay.png", dpi=150); plt.close(fig)

# ---------- 3. before/after forest plot --------------------------------------------
e = ev[(ev.ring == CORE) & ev.diff_C.notna()].copy()
fig, ax = plt.subplots(figsize=(7, 0.55 * len(e) + 1.5))
e["y"] = e.site_id.astype("category").cat.codes
for m, c in (("d_bg", "#d95f02"), ("d_ctrl", "#7570b3")):
    s = e[e.metric == m]
    ax.errorbar(s.diff_C, s.y + (0.12 if m == "d_ctrl" else -0.12),
                xerr=[s.diff_C - s.ci95_low, s.ci95_high - s.diff_C], fmt="o", color=c, label=m, capsize=2)
lab = e.groupby("y").site_id.first()
ax.set_yticks(lab.index); ax.set_yticklabels(lab.values, fontsize=7)
ax.axvline(0, color="k", lw=.6); ax.set_xlabel("After minus before (°C), 0-300 m ring"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "3_before_after_forest.png", dpi=150); plt.close(fig)

# ---------- 4. small multiples: time series with phases ----------------------------
ba = sites[sites.design == "before_after"].site_id
ba = [sid for sid in ba if len(sc[(sc.site_id == sid) & sc["warm"]].dropna(subset=[f"d_bg_{CORE}"])) >= 5]
ncols = 3
nrows = int(np.ceil(len(ba) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3 * nrows), sharey=True, squeeze=False)
for ax, sid in zip(axes.ravel(), ba):
    d = sc[(sc.site_id == sid) & sc["warm"]].dropna(subset=[f"d_bg_{CORE}"])
    ax.scatter(d.date, d[f"d_bg_{CORE}"], s=8, alpha=.5)
    yr = d.groupby(d.date.dt.year)[f"d_bg_{CORE}"].median(); ax.plot(pd.to_datetime(yr.index.astype(str)) + pd.DateOffset(months=6), yr.values, "k-", lw=1.5)
    r = sites[sites.site_id == sid].iloc[0]
    if pd.notna(r.con_date): ax.axvline(r.con_date, color="red", ls="--")
    if pd.notna(r.op_date): ax.axvline(r.op_date, color="green", ls="--")
    ax.axhline(0, color="k", lw=.4); ax.set_title(sid, fontsize=8)
for ax in axes.ravel()[len(ba):]:
    ax.remove()
fig.supylabel("0-300 m minus 2-3 km (°C)"); fig.tight_layout(); fig.savefig(FIG / "4_timeseries.png", dpi=130); plt.close(fig)

# ---------- 5. what explains the heat? land cover (Sentinel-2, 2018+) ---------------
m = pd.read_csv(OUT / "monthly.csv")
if {"NDVI_0-300m", "NDBI_0-300m"} <= set(m.columns):
    x = m.dropna(subset=["NDVI_0-300m", "NDVI_2000-3000m", f"d_bg_{CORE}"])
    x = x.assign(dNDVI=x["NDVI_0-300m"] - x["NDVI_2000-3000m"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(x.dNDVI, x[f"d_bg_{CORE}"], s=8, alpha=.4)
    b = np.polyfit(x.dNDVI, x[f"d_bg_{CORE}"], 1); xs = np.linspace(x.dNDVI.min(), x.dNDVI.max(), 20)
    ax.plot(xs, np.polyval(b, xs), "r-"); ax.set_xlabel("NDVI core minus background (greener →)")
    ax.set_ylabel("LST core minus background (°C)")
    ax.set_title(f"Vegetation loss vs heat  (slope {b[0]:.1f} °C per 1.0 NDVI)")
    fig.tight_layout(); fig.savefig(FIG / "5_ndvi_vs_lst.png", dpi=150); plt.close(fig)

# ---------- 6. sturdier before/after: sensor fixed effect + year-block bootstrap ----
def block_boot(df, col, n=2000, seed=0):
    rng = np.random.default_rng(seed); yrs = df.date.dt.year.unique(); out = []
    for _ in range(n):
        pick = rng.choice(yrs, len(yrs)); b = pd.concat([df[df.date.dt.year == y] for y in pick])
        a, p = b[b.period == "pre"][col], b[b.period == "post"][col]
        if len(a) > 2 and len(p) > 2: out.append(p.mean() - a.mean())
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)

rows = []
for sid in ba:
    r = sites[sites.site_id == sid].iloc[0]; d = sc[(sc.site_id == sid) & sc.warm].dropna(subset=[f"d_bg_{CORE}"]).copy()
    if pd.isna(r.con_date): continue
    post0 = r.op_date if pd.notna(r.op_date) and r.op_date >= r.con_date else r.con_date
    d["period"] = np.where(d.date < r.con_date - pd.DateOffset(years=2), "pre", np.where(d.date >= post0, "post", "gap"))
    d = d[d.period != "gap"]
    if (d.period == "pre").sum() < 5 or (d.period == "post").sum() < 5: continue
    col = f"d_bg_{CORE}"; diff = d[d.period == "post"][col].mean() - d[d.period == "pre"][col].mean()
    lo, hi = block_boot(d, col); rows.append(dict(site_id=sid, diff=diff, lo=lo, hi=hi))
pd.DataFrame(rows).round(2).to_csv(OUT / "event_summary_blockboot.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("charts written to", FIG)
