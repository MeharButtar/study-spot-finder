"""Ranking, band-traffic and projected weekday busyness charts."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import load

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
SHORT = {"LL1": "Love Library 1F", "LL2": "Love Library 2F", "LL3": "Love Library 3F", "LL4": "Love Library 4F",
         "LL5": "Love Library 5F", "LA2": "Lib. Addition 2F\n(After-Hours)", "SH": "Storm Hall"}

a = pd.read_csv(os.path.join(OUT, "areas.csv"), index_col=0)

# 1) ranking: study score, with wifi score and busyness as small multiples
r = a.sort_values("study_score")
fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), dpi=150, sharey=True, gridspec_kw={"wspace": 0.08})
for ax, col, title, color in [(axs[0], "study_score", "Study Spot Score\n(higher = better)", BLUE),
                              (axs[1], "wifi_score", "WiFi Score\n(signal strength)", AQUA),
                              (axs[2], "busy_index", "Busyness Index\n(higher = more crowded)", ORANGE)]:
    ax.barh([SHORT[i] for i in r.index], r[col], color=color, height=0.62)
    for y, v in enumerate(r[col]):
        ax.text(v + 1.5, y, f"{v:.0f}", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, 112); ax.set_title(title, fontsize=11, fontweight="bold", loc="left", color=INK)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
axs[0].get_yticklabels()[-1].set_fontweight("bold")
fig.suptitle("Which study spot should you pick?  Measured Sat 12/05, 2 to 3 pm", x=0.01, y=1.07, ha="left", fontsize=13, fontweight="bold")
fig.text(0.01, -0.02, "Study score = 70% WiFi score + 30% (100 - busyness).  WiFi score = median best-AP RSSI, % of points above -67 dBm, 5 GHz signal.  "
         "Busyness = active devices + airtime traffic, relative to the busiest spot.", fontsize=8, color=INK2)
fig.savefig(os.path.join(OUT, "chart_ranking.png"), bbox_inches="tight"); plt.close(fig)

# 2) 2.4 vs 5 GHz traffic per channel
s, b = load()
f24 = b[b.channel <= 14].pkts.mean() / 2.5; f5 = b[b.channel > 14].pkts.mean() / 2.5
fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=150)
ax.bar(["2.4 GHz\n(channels 1, 6, 11)", "5 GHz\n(many channels)"], [f24, f5], color=[ORANGE, BLUE], width=0.55)
for x, v in enumerate([f24, f5]): ax.text(x, v + 4, f"{v:.0f} frames/s", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Avg frames per second on a channel"); ax.set_ylim(0, f24 * 1.2)
ax.set_title(f"2.4 GHz is {f24/f5:.1f}x more crowded per channel", fontsize=12, fontweight="bold", loc="left")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
fig.text(0.01, -0.03, f"{len(b)} busyness samples, 28 points, all spots combined.", fontsize=8, color=INK2)
fig.savefig(os.path.join(OUT, "chart_bands.png"), bbox_inches="tight"); plt.close(fig)

# 3) projected weekday busyness (anchored on the Saturday 2-3 pm measurement)
hours = np.arange(8, 23)
profile = np.array([.25, .40, .62, .82, .97, 1.0, .96, .92, .86, .72, .62, .56, .46, .32, .18])  # typical weekday campus library occupancy
WEEKDAY_FACTOR = 1.8   # weekday vs Saturday at the same hour (assumption)
anchor = np.interp(14.5, hours, profile)
series = [("LL1", BLUE), ("LL2", ORANGE), ("LA2", AQUA), ("LL5", YELLOW)]
fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
ends = []
for key, col in series:
    devs = a.loc[key, "active_devices"] * WEEKDAY_FACTOR * profile / anchor
    ax.plot(hours, devs, color=col, lw=2.2)
    ax.plot(14.5, a.loc[key, "active_devices"], "o", ms=8, color=col, mec="white", mew=2)
    ends.append([devs[-1], SHORT[key].replace("\n", " "), col])
ends.sort(key=lambda e: e[0])
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 2.2)
for y, name, col in ends:
    ax.plot([22.05, 22.35], [y, y], color=col, lw=2.2)
    ax.text(22.5, y, name, va="center", fontsize=9, color=INK)
ax.axvspan(11, 15, color="#f4f4f4", zorder=0); ax.text(13, ax.get_ylim()[1] * 0.99, "typical peak", ha="center", va="top", fontsize=9, color=INK2)
ax.set_xticks(hours[::2]); ax.set_xticklabels([f"{h if h <= 12 else h-12}{'am' if h < 12 else 'pm'}" for h in hours[::2]])
ax.set_xlim(8, 25.2); ax.set_ylabel("Active devices on nearby APs")
ax.set_title("Projected weekday busyness by hour  (dots = our Saturday 2 to 3 pm measurement)", fontsize=12, fontweight="bold", loc="left")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
fig.text(0.01, -0.03, "PROJECTED: weekday curve = Saturday measurement x 1.8, shaped by a typical campus-library occupancy profile. Not measured.",
         fontsize=8, color=INK2)
fig.savefig(os.path.join(OUT, "chart_weekday_projection.png"), bbox_inches="tight"); plt.close(fig)
print("ok", round(f24, 1), round(f5, 1), round(f24 / f5, 2))
