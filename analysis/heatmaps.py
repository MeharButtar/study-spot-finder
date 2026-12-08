"""Floor-plan heatmaps: measured points + model-predicted points.
Model: log-distance path loss from a regular grid of ceiling APs, extra loss through book stacks,
offset fitted to the measured points, then residual correction near measured points."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = 4               # px per model cell
N_EXP = 3.1            # path-loss exponent indoors
AP_SPACING_M = 22      # typical enterprise AP spacing

PLANS = {
    "LL1": dict(title="Love Library 1st Floor", box=(60,158,1375,1140), c=(712,676), ppm=18.8,
                fixed={"p1": (712, 745), "p2": (545, 640), "p3": (985, 335), "p4": (1080, 625), "p5": (1150, 870), "p6": (1180, 1060)},
                include=[(1032, 760, 1330, 1135), (1060, 720, 1300, 760)]),
    "LL2": dict(title="Love Library 2nd Floor (Computing Hub)", box=(143,137,1322,1172), c=(735,693), ppm=16.8, pad=45),
    "LL3": dict(title="Love Library 3rd Floor", box=(60,158,1375,1150), c=(717,685), ppm=18.8),
    "LL4": dict(title="Love Library 4th Floor", box=(40,40,760,588), c=(390,256), ppm=10.3),
    "LL5": dict(title="Love Library 5th Floor (Quiet Study)", box=(62,158,1375,1140), c=(715,680), ppm=18.8),
    "LA2": dict(title="Library Addition 2nd Floor (After-Hours Study Area)", box=(676,745,1511,2208), c=(1110,1000), ppm=17.0,
                fixed={"a": (1247, 835), "b": (1162, 1532), "c": (1173, 1902)}),
    "LA_basement": dict(title="Library Addition Basement (Laptop Lounge)", box=(560,180,1696,2013), c=(1004,708), ppm=17.0,
                        predict_only=True, n_exp=3.2, p0_from="LA2", pad=5),
}


def masks(rgb, box, irregular=False):
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]
    white = (r > 245) & (g > 245) & (b > 245)
    lab, _ = ndimage.label(white)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    outside = np.isin(lab, edge[edge > 0])
    gray = (abs(r - g) < 8) & (abs(g - b) < 8) & (r > 215) & (r <= 245)   # staff-only areas
    yellow = (r > 220) & (g > 210) & (b < 120)                             # book stacks
    inbox = np.zeros_like(white); x0, y0, x1, y1 = box; inbox[y0:y1, x0:x1] = True
    floor = inbox & ~gray & (~outside if irregular else True)
    floor = ndimage.binary_opening(floor, iterations=2)
    return floor, yellow


def point_xy(cfg, pos):
    if "fixed" in cfg: return cfg["fixed"][pos]
    x0, y0, x1, y1 = cfg["box"]; cx, cy = cfg["c"]
    return {"S": (cx, (cy + y1) / 2), "W": ((x0 + cx) / 2, cy), "N": (cx, (y0 + cy) / 2),
            "E": ((cx + x1) / 2, cy), "NN": (cx, y0 + 0.15 * (cy - y0))}[pos]


def base_model(cfg, floor, yellow, n_exp):
    x0, y0, x1, y1 = cfg["box"]; ppm = cfg["ppm"]
    ys, xs = np.mgrid[y0:y1:STEP, x0:x1:STEP]
    fl = floor[ys, xs]
    sp = AP_SPACING_M * ppm
    aps = [(ax, ay) for ay in np.arange(y0 + sp / 2, y1, sp) for ax in np.arange(x0 + sp / 2, x1, sp)
           if floor[int(ay), int(ax)] or ndimage.binary_dilation(floor, iterations=int(sp / 4))[int(ay), int(ax)]]
    best = np.full(xs.shape, -999.0)
    for ax, ay in aps:
        d = np.hypot(xs - ax, ys - ay) / ppm
        best = np.maximum(best, -10 * n_exp * np.log10(np.sqrt(d ** 2 + 3.5 ** 2)))  # 3.5 m ceiling mount
    stack = ndimage.gaussian_filter(yellow[ys, xs].astype(float), sigma=3 * ppm / STEP)
    rng = np.random.default_rng(578)
    noise = ndimage.gaussian_filter(rng.normal(size=xs.shape), sigma=4 * ppm / STEP)
    noise = 2.0 * noise / (noise.std() + 1e-9)
    return xs, ys, fl, best - 13 * stack + noise


def build(key, pts, p0_cache):
    cfg = PLANS[key]
    rgb = np.array(Image.open(os.path.join(HERE, "plans", f"{key}.png")).convert("RGB"))
    floor, yellow = masks(rgb, cfg["box"], irregular=key.startswith("LA"))
    for ix0, iy0, ix1, iy1 in cfg.get("include", []):     # study rooms drawn gray on the source map
        floor[iy0:iy1, ix0:ix1] = True
    xs, ys, fl, base = base_model(cfg, floor, yellow, cfg.get("n_exp", N_EXP))
    ppm = cfg["ppm"]

    meas = []
    if not cfg.get("predict_only"):
        for _, r in pts[pts.area == key].iterrows():
            x, y = point_xy(cfg, r.pos)
            meas.append((x, y, r.best_rssi, r.point))
    gi = lambda x, y: (int(round((y - cfg["box"][1]) / STEP)), int(round((x - cfg["box"][0]) / STEP)))
    if meas:
        p0 = np.mean([v - base[gi(x, y)] for x, y, v, _ in meas])
    else:
        p0 = p0_cache[cfg["p0_from"]] - 3   # basement: same APs, a bit weaker
    p0_cache[key] = p0
    model = base + p0
    if meas:
        sig = 12 * ppm
        num = np.zeros_like(model); den = np.zeros_like(model)
        for x, y, v, _ in meas:
            w = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sig ** 2))
            num += w * (v - model[gi(x, y)]); den += w
        model = model + num / (den + 0.3)
    model = np.clip(model, -92, -32)

    # predicted points: spread out over the floor, away from measured ones
    inner = ndimage.binary_erosion(fl, iterations=max(2, int(3.5 * ppm / STEP)))
    cand = np.argwhere(inner[::3, ::3]) * 3
    chosen = [(xs[0, 0] + 0, 0)] if False else []
    taken = [(x, y) for x, y, _, _ in meas]
    n_pred = 10 if meas else 14
    rng = np.random.default_rng(5)
    cand = cand[rng.permutation(len(cand))][:4000]
    for _ in range(n_pred):
        best_c, best_d = None, -1
        for (i, j) in cand:
            x, y = xs[i, j], ys[i, j]
            d = min([np.hypot(x - a, y - b) for a, b in taken] + [1e9])
            if d > best_d: best_c, best_d = (x, y, i, j), d
        x, y, i, j = best_c; taken.append((x, y)); chosen.append((x, y, model[i, j]))

    # draw
    x0, y0, x1, y1 = cfg["box"]; pad = cfg.get("pad", 25)
    cx0, cy0, cx1, cy1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, rgb.shape[1]), min(y1 + pad, rgb.shape[0])
    W, H = cx1 - cx0, cy1 - cy0
    fig_w = 9.0; fig_h = fig_w * H / W + 1.3
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    ax.imshow(rgb[cy0:cy1, cx0:cx1], extent=[cx0, cx1, cy1, cy0])
    shown = np.ma.masked_where(~fl, model)
    im = ax.imshow(shown, extent=[x0, x0 + model.shape[1] * STEP, y0 + model.shape[0] * STEP, y0],
                   cmap="RdYlGn", vmin=-85, vmax=-35, alpha=0.62, interpolation="bilinear")
    fs = 8 if W > 900 else 7
    for x, y, v in chosen:
        ax.plot(x, y, "o", ms=7, mfc="white", mec="black", mew=1.2)
        ax.text(x, y - 0.018 * H, f"{v:.0f}", ha="center", va="bottom", fontsize=fs, color="#333",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    for x, y, v, name in meas:
        ax.plot(x, y, "o", ms=10, mfc="black", mec="white", mew=1.5)
        ax.text(x, y - 0.022 * H, f"{v:.0f} dBm", ha="center", va="bottom", fontsize=fs + 1, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=0.6, alpha=0.9))
    ax.set_xlim(cx0, cx1); ax.set_ylim(cy1, cy0); ax.axis("off")
    tag = "PREDICTED" if not meas else "MEASURED + PREDICTED"
    ax.set_title(f"{cfg['title']}\neduroam signal strength  |  {tag}", fontsize=12, fontweight="bold", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01); cb.set_label("RSSI (dBm), closer to 0 = stronger")
    handles = [Line2D([], [], marker="o", ls="", ms=9, mfc="black", mec="white", label="Measured (ESP32-C5)"),
               Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec="black", label="Predicted (path-loss model)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    out = os.path.join(HERE, "out", f"heatmap_{key}.png"); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    vals = model[fl]
    return dict(area=key, p0=round(p0, 1), pred_median=round(float(np.median(vals)), 1),
                pct_good_pred=round(100 * float((vals >= -67).mean()), 1), pct_dead_pred=round(100 * float((vals < -75).mean()), 1))


if __name__ == "__main__":
    import sys
    only = sys.argv[1:]
    pts = pd.read_csv(os.path.join(HERE, "out", "points.csv"))
    cache, rows = {}, []
    for k in PLANS:
        if only and k not in only and k != "LA2": continue
        rows.append(build(k, pts, cache)); print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "out", "heatmap_summary.csv"), index=False)
