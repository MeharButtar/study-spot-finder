"""Combined ranking: measured spots + predicted buildings (predicted rows are lighter and tagged)."""
import os, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
SHORT = {"LL1": "Love Library 1F", "LL2": "Love Library 2F", "LL3": "Love Library 3F", "LL4": "Love Library 4F",
         "LL5": "Love Library 5F", "LA2": "Lib. Addition 2F", "SH": "Storm Hall",
         "pavilion": "Bell Pavilion / E. Commons", "union": "Student Union", "charles": "Charles study spot", "gmcs": "GMCS 1F"}
m = pd.read_csv(os.path.join(OUT, "areas.csv"), index_col=0)[["median_rssi", "pct_good", "median_5g", "active_devices"]]
m["pred"] = False
p = pd.read_csv(os.path.join(OUT, "predicted_buildings.csv")).set_index("area")
p = p[p.index != "stormhall"]          # Storm Hall stays as its measured row
p = p.assign(median_5g=p.median_rssi, pred=True)[["median_rssi", "pct_good", "median_5g", "active_devices", "pred"]]
a = pd.concat([m, p])
sig = ((a.median_rssi + 80) / 40).clip(0, 1); g5 = ((a.median_5g + 80) / 40).clip(0, 1)
a["wifi_score"] = (100 * (0.6 * sig + 0.25 * a.pct_good / 100 + 0.15 * g5)).round(0)
a["busy_index"] = (100 * a.active_devices / a.active_devices.max()).round(0)
a["study_score"] = (0.7 * a.wifi_score + 0.3 * (100 - a.busy_index)).round(0)
a = a.sort_values("study_score"); a.to_csv(os.path.join(OUT, "ranking_all.csv"))
labels = [SHORT[i] + ("  (pred.)" if a.loc[i, "pred"] else "") for i in a.index]
fig, axs = plt.subplots(1, 3, figsize=(12.5, 5.6), dpi=150, sharey=True, gridspec_kw={"wspace": 0.08})
for ax, col, title, color in [(axs[0], "study_score", "Study Spot Score", "#257de0"),
                              (axs[1], "wifi_score", "WiFi Score", "#00b894"),
                              (axs[2], "busy_index", "Busyness Index", "#f47230")]:
    for y, (i, r) in enumerate(a.iterrows()):
        ax.barh(y, r[col], color=color, height=0.62, alpha=0.4 if r.pred else 1.0,
                hatch="///" if r.pred else None, edgecolor="white" if r.pred else color, lw=0)
        ax.text(r[col] + 1.5, y, f"{r[col]:.0f}", va="center", fontsize=9)
    ax.set_xlim(0, 112); ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.xaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(range(len(a))); axs[0].set_yticklabels(labels, fontsize=9)
fig.suptitle("All study spots: measured (solid) vs predicted (hatched)", x=0.01, y=1.02, ha="left", fontsize=13, fontweight="bold")
fig.text(0.01, -0.02, "Predicted rows come from the path-loss model fit to our library + Storm Hall measurements, not from surveys.", fontsize=8, color="#6b6b6b")
fig.savefig(os.path.join(OUT, "chart_ranking_all.png"), bbox_inches="tight"); plt.close(fig)
print(a[["wifi_score", "busy_index", "study_score", "pred"]].iloc[::-1].to_string())
