"""
Run with: python 02_analyze.py (from the folder that holds output/, no args needed)

Requires:  pip install pandas numpy matplotlib
    output/sites.csv
    output/landsat_all.csv
    output/s2_monthly.csv    (optional, only adds the NDVI/NDWI/NDBI columns to monthly.csv)

Code overview:
1) Cleans the Landsat data (throws out rings that are too cloudy) and lines up every ring's temperature from the same scene
        This outputs scene_level.csv, each row is one site on one date with a temperature for every ring
2) Removes weather and season from the temperatures by comparing each ring to a reference from that SAME scene
        d_bg_<ring>   = ring temp minus that site's own 2-3 km ring (local background)
        d_ctrl_<ring> = ring temp minus the average of the control sites' 0-300 m ring (forest reference)
3) Averages the scenes into months and attaches the Sentinel-2 indexes
        This outputs monthly.csv, each row is one site's month
4) Compares warm-season temps before vs after construction for the before_after sites
        This outputs event_summary.csv, each row is one site, metric, and ring
5) Averages the Landsat 8/9 era (2013 on) deltas for every data center
        This outputs cross_section_summary.csv, each row is one site
6) Plots a time series for each before_after site that has enough data
        This outputs plots/<site_id>.png
"""

### Setup
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


### Configuration
OUT = Path("output")

MIN_VALID_FRAC = 0.70        # Ring needs at least this fraction of clear land pixels in a scene or it gets thrown out
MIN_CONTROLS = 2             # Number of controls that must be clear on the same date and satellite to use the control reference
WARM_MONTHS = (5, 6, 7, 8, 9)   # Months heat islands are strongest in (all the before/after stats use only these)
CORE_RING, BG_RING = "0-300m", "2000-3000m"   # Ring on the site itself, and the ring used as the local background
PRE_BUFFER_MONTHS = 24       # Throws out the 2 years before construction (land clearing and building muddy the "before")
CROSS_SECTION_START = "2013-01-01"   # Landsat 8/9 era only, so every site is compared with the same sensors
MIN_PLOT_SCENES = 5          # Sites with fewer warm-season scenes than this don't get a plot
MAKE_PLOTS = True


### Loading
def load(): # Reads in the files made by the extraction script (Sentinel-2 file is optional)
    sites = pd.read_csv(OUT / "sites.csv", parse_dates=["con_date", "op_date"])
    ls = pd.read_csv(OUT / "landsat_all.csv", parse_dates=["date"])
    s2_path = OUT / "s2_monthly.csv"
    s2 = pd.read_csv(s2_path) if s2_path.exists() else pd.DataFrame()
    return sites, ls, s2


### Scene Level
def scene_table(sites: pd.DataFrame, ls: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]: # One row per site and scene, with a temperature for every ring plus the delta measures
    # Keeps only rings with enough clear land
    ls = ls[(ls["valid_frac"] >= MIN_VALID_FRAC) & ls["LST"].notna()].copy()
    rings = sorted(ls["ring"].unique(), key=lambda r: int(r.split("-")[0]))

    # Puts every ring side by side for the same site, date, and satellite (controls are removed, they're only a reference)
    wide = ls.pivot_table(index=["site_id", "date", "sat"], columns="ring", values="LST").reset_index()
    wide = wide[~wide["site_id"].str.startswith("CTRL")].copy()

    # Local background delta (ring minus the same site's 2-3 km ring)
    for r in rings:
        if r != BG_RING and BG_RING in wide:
            wide[f"d_bg_{r}"] = wide[r] - wide[BG_RING]

    # Control delta (ring minus the average control 0-300 m ring on that date and satellite)
    ctrl = ls[ls["site_id"].str.startswith("CTRL") & (ls["ring"] == CORE_RING)]
    cmean = (ctrl.groupby(["date", "sat"])["LST"].agg(ctrl_LST="mean", n_ctrl="count").reset_index())
    cmean = cmean[cmean["n_ctrl"] >= MIN_CONTROLS]
    wide = wide.merge(cmean, on=["date", "sat"], how="left")
    for r in rings:
        wide[f"d_ctrl_{r}"] = wide[r] - wide["ctrl_LST"]

    # Time labels, and whether the scene is in the warm season
    wide["month"] = wide["date"].dt.to_period("M").astype(str)
    wide["year"] = wide["date"].dt.year
    wide["warm"] = wide["date"].dt.month.isin(WARM_MONTHS)

    # Attaches site info (name, cluster, design, dates)
    keep = ["site_id", "label", "cluster_id", "design", "con_date", "op_date", "con_quality"]
    wide = wide.merge(sites[keep], on="site_id", how="left")
    return wide, rings


### Monthly
def monthly_table(scene: pd.DataFrame, s2: pd.DataFrame, rings: list[str]) -> pd.DataFrame: # Averages scenes into one row per site and month, then adds Sentinel-2 indexes
    value_cols = [c for c in scene.columns if c.startswith(("d_bg_", "d_ctrl_"))] + rings
    m = (scene.groupby(["site_id", "month"])[value_cols].mean()
         .join(scene.groupby(["site_id", "month"]).size().rename("n_scenes"))
         .reset_index())
    if len(s2):
        idx = s2.pivot_table(index=["site_id", "month"], columns="ring", values=["NDVI", "NDWI", "NDBI"])
        idx.columns = [f"{v}_{r}" for v, r in idx.columns]
        m = m.merge(idx.reset_index(), on=["site_id", "month"], how="left")
    return m


### Before / After
def event_summary(scene: pd.DataFrame, rings: list[str]) -> pd.DataFrame: # Warm-season temp before vs after construction, with a 95% confidence interval
    rows = []
    for sid, g in scene[scene["design"] == "before_after"].groupby("site_id"):
        con, opd = g["con_date"].iloc[0], g["op_date"].iloc[0]

        # "After" starts when the site is operational (or at construction if that date is missing or earlier than construction)
        post_start = con if (pd.isna(opd) or opd < con) else opd
        pre_end = con - pd.DateOffset(months=PRE_BUFFER_MONTHS)
        w = g[g["warm"]]
        pre, post = w[w["date"] < pre_end], w[w["date"] >= post_start]

        for metric in ("d_bg", "d_ctrl"):
            for r in rings:
                col = f"{metric}_{r}"
                if col not in w or (metric == "d_bg" and r == BG_RING): # Background ring minus itself is always 0
                    continue
                a, b = pre[col].dropna(), post[col].dropna()

                # Needs at least 3 scenes on each side or the row just gets a note
                if len(a) < 3 or len(b) < 3:
                    rows.append(dict(site_id=sid, label=g["label"].iloc[0], metric=metric, ring=r,
                                     n_pre=len(a), n_post=len(b), note="too few warm-season scenes"))
                    continue

                diff = b.mean() - a.mean()
                se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                rows.append(dict(site_id=sid, label=g["label"].iloc[0], cluster_id=g["cluster_id"].iloc[0],
                                 metric=metric, ring=r, pre_mean=a.mean(), post_mean=b.mean(),
                                 diff_C=diff, ci95_low=diff - 1.96 * se, ci95_high=diff + 1.96 * se,
                                 n_pre=len(a), n_post=len(b), pre_end=pre_end.date(),
                                 post_start=post_start.date(), note=""))
    return pd.DataFrame(rows)


### Cross Section
def cross_section(scene: pd.DataFrame) -> pd.DataFrame: # Average delta for every site in the Landsat 8/9 era (this includes pre-construction scenes, see 03_charts.py for operating only)
    w = scene[scene["warm"] & (scene["date"] >= CROSS_SECTION_START)]
    cols = [c for c in w.columns if c.startswith(("d_bg_", "d_ctrl_"))]
    out = w.groupby(["site_id", "label", "cluster_id", "design"])[cols].mean()
    out["n_scenes"] = w.groupby(["site_id", "label", "cluster_id", "design"]).size()
    return out.reset_index()


### Plots
def make_plots(scene: pd.DataFrame, summary: pd.DataFrame) -> None: # One time series per before_after site, titled with its site code
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (OUT / "plots").mkdir(exist_ok=True)
    col = f"d_bg_{CORE_RING}"
    for sid, g in scene[scene["design"] == "before_after"].groupby("site_id"):
        w = g[g["warm"]].dropna(subset=[col])
        if len(w) < MIN_PLOT_SCENES: # Skips sites with no data to plot
            continue
        con, opd = g["con_date"].iloc[0], g["op_date"].iloc[0]

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.scatter(w["date"], w[col], s=14, alpha=0.7)
        ax.axvline(con - pd.DateOffset(months=PRE_BUFFER_MONTHS), color="grey", ls=":", label="pre-period ends")
        ax.axvline(con, color="red", ls="--", label="construction date")
        if pd.notna(opd):
            ax.axvline(opd, color="green", ls="--", label="operational date")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_ylabel(f"LST {CORE_RING} minus {BG_RING} (°C)")
        ax.set_title(f"{sid}  (warm-season scenes)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "plots" / f"{sid}.png", dpi=130)
        plt.close(fig)


### Main Function
def main() -> None:
    sites, ls, s2 = load()
    scene, rings = scene_table(sites, ls)
    scene.to_csv(OUT / "scene_level.csv", index=False)

    monthly = monthly_table(scene, s2, rings)
    monthly.to_csv(OUT / "monthly.csv", index=False)

    ev = event_summary(scene, rings)
    ev.to_csv(OUT / "event_summary.csv", index=False)

    cs = cross_section(scene)
    cs.to_csv(OUT / "cross_section_summary.csv", index=False)

    if MAKE_PLOTS:
        make_plots(scene, ev)

    # Prints a quick summary
    print(f"scenes used: {scene[['date', 'sat']].drop_duplicates().shape[0]}, "
          f"site-scene rows: {len(scene)}, controls matched on "
          f"{scene['ctrl_LST'].notna().mean():.0%} of rows")
    if len(ev):
        shown = ev[(ev["metric"] == "d_bg") & (ev["ring"] == CORE_RING)]
        print("\nBefore -> after change in (0-300 m minus 2-3 km), warm season, deg C:")
        cols = [c for c in ("label", "pre_mean", "post_mean", "diff_C", "ci95_low", "ci95_high",
                            "n_pre", "n_post", "note") if c in shown]
        print(shown[cols].round(2).to_string(index=False))
    print("\nReminder: sites in the same cluster_id are NOT independent - average or pick one per cluster "
          "before running any test across sites.")


### Actually Runs the Code
if __name__ == "__main__":
    main()
