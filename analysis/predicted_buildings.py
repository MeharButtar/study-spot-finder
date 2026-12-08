"""Predicted coverage for buildings we did not survey (satellite footprints).
Same idea as heatmaps.py: grid of ceiling APs + log-distance path loss + weaker signal near exterior walls.
Levels are set from what we measured in the library and Storm Hall; Storm Hall is anchored on its 2 real points."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
SCALE = 3          # upscale small satellite crops for rendering
N_EXP, AP_SPACING_M = 3.1, 22

BUILDINGS = {
    "pavilion": dict(title="Charles B. Bell Jr. Pavilion / East Commons", ppm=5.6, target=-62, n_pred=12,
                     polys=[[(15,2),(285,2),(285,75),(568,75),(568,345),(340,345),(340,470),(15,470)],
                            [(568,95),(668,95),(668,345),(568,345)]]),
    "union": dict(title="Conrad Prebys Aztec Student Union", ppm=3.8, target=-55, n_pred=12,
                  polys=[[(18,40),(150,40),(150,225),(265,225),(265,40),(520,40),(520,355),(18,355)]]),
    "stormhall": dict(title="Storm Hall", ppm=5.0, target=-62, n_pred=9,
                      polys=[[(12,2),(100,2),(100,505),(12,505)]],
                      measured=[((56, 150), -60.7, "SH"), ((56, 360), -61.5, "SH2")]),
    "charles": dict(title="Charles Study Spot", ppm=3.8, target=-66, n_pred=5,
                    polys=[[(8,4),(112,4),(112,122),(8,122)]]),
    "gmcs": dict(title="GMCS 1st Floor", ppm=3.9, target=-58, n_pred=9,
                 polys=[[(30,92),(98,22),(322,250),(342,300),(300,362),(262,362),(190,282),(30,122)]]),
}
# predicted busyness, active devices at the same Saturday 2-3 pm window as our measurements
PRED_DEVICES = {"pavilion": 24, "union": 26, "charles": 6, "gmcs": 9}


def build(key, cfg):
    img = Image.open(os.path.join(HERE, "sat", f"{key}.png")).convert("RGB")
    W, H = img.size
    rgb = np.array(img.resize((W * SCALE, H * SCALE), Image.LANCZOS))
    ppm = cfg["ppm"] * SCALE
    ys, xs = np.mgrid[0:H * SCALE, 0:W * SCALE]
    mask = np.zeros(xs.shape, bool)
    for poly in cfg["polys"]:
        mask |= Path([(x * SCALE, y * SCALE) for x, y in poly]).contains_points(
            np.c_[xs.ravel(), ys.ravel()]).reshape(xs.shape)
    # APs on a grid inside the footprint
    sp = AP_SPACING_M * ppm
    aps = [(ax, ay) for ay in np.arange(sp / 2, H * SCALE, sp) for ax in np.arange(sp / 2, W * SCALE, sp)
           if mask[int(ay), int(ax)]]
    if not aps:
        cy, cx = ndimage.center_of_mass(mask); aps = [(cx, cy)]
    best = np.full(xs.shape, -999.0)
    for ax, ay in aps:
        d = np.hypot(xs - ax, ys - ay) / ppm
        best = np.maximum(best, -10 * N_EXP * np.log10(np.sqrt(d ** 2 + 3.5 ** 2)))
    edge_m = ndimage.distance_transform_edt(mask) / ppm
    best -= 7 * np.clip(1 - edge_m / 6, 0, 1)                      # exterior walls / windows
    rng = np.random.default_rng(hash(key) % 2**32)
    noise = ndimage.gaussian_filter(rng.normal(size=xs.shape), sigma=4 * ppm)
    best += 2.0 * noise / (noise.std() + 1e-9)

    meas = [((x * SCALE, y * SCALE), v, n) for (x, y), v, n in cfg.get("measured", [])]
    if meas:
        model = best + (cfg["target"] - np.median(best[mask]))
        sig = 25 * ppm; num = np.zeros_like(model); den = np.zeros_like(model)
        for (x, y), v, _ in meas:
            w = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sig ** 2))
            num += w * (v - model[int(y), int(x)]); den += w
        model += 0.5 * num / (den + 3.0)   # light pull toward the real readings
    else:
        model = best + (cfg["target"] - np.median(best[mask]))
    model = np.clip(model, -92, -32)

    # predicted points: spread out, inset from walls
    inner = mask & (edge_m > 2.5)
    cand = np.argwhere(inner[::6, ::6]) * 6
    taken = [p for p, _, _ in meas]; chosen = []
    for _ in range(cfg["n_pred"]):
        dists = np.array([min([np.hypot(c[1] - a, c[0] - b) for a, b in taken] + [1e9]) for c in cand])
        i, j = cand[int(dists.argmax())]; taken.append((j, i)); chosen.append((j, i, model[i, j]))

    fig_w = 8.5 if W > H else 4.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * H / W + 1.2), dpi=150)
    ax.imshow(rgb)
    im = ax.imshow(np.ma.masked_where(~mask, model), cmap="RdYlGn", vmin=-85, vmax=-35, alpha=0.6)
    fs = 8
    for x, y, v in chosen:
        ax.plot(x, y, "o", ms=7, mfc="white", mec="black", mew=1.2)
        ax.text(x, y - 0.02 * H * SCALE, f"{v:.0f}", ha="center", va="bottom", fontsize=fs,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    for (x, y), v, n in meas:
        ax.plot(x, y, "o", ms=10, mfc="black", mec="white", mew=1.5)
        ax.text(x, y - 0.02 * H * SCALE, f"{v:.0f} dBm", ha="center", va="bottom", fontsize=fs + 1, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=0.6))
    ax.axis("off")
    tag = "MEASURED + PREDICTED" if meas else "PREDICTED"
    ax.set_title(f"{cfg['title']}\neduroam signal  |  {tag}", fontsize=11, fontweight="bold", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("RSSI (dBm)")
    hs = [Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec="black", label="Predicted")]
    if meas: hs.insert(0, Line2D([], [], marker="o", ls="", ms=9, mfc="black", mec="white", label="Measured"))
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"heatmap_pred_{key}.png"), bbox_inches="tight"); plt.close(fig)
    v = model[mask]
    return dict(area=key, name=cfg["title"], median_rssi=round(float(np.median(v)), 1),
                worst_rssi=round(float(np.percentile(v, 2)), 1), pct_good=round(100 * float((v >= -67).mean()), 1),
                active_devices=PRED_DEVICES.get(key), source="measured+predicted" if meas else "predicted")


if __name__ == "__main__":
    rows = [build(k, c) for k, c in BUILDINGS.items()]
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "predicted_buildings.csv"), index=False); print(df.to_string())
