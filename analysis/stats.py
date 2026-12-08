"""CS578 Study Spot Finder: per-point and per-area stats from the ESP32 survey logs."""
import glob, os, pandas as pd, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# label -> (area, position) ; positions for floors 2-5 = south, west, north, east (south first, clockwise)
LABELS = {
    "LIB1": ("LL1", "p1"), "LIB1.1": ("LL1", "p2"), "LIB1.2": ("LL1", "p3"),
    "LIB1.3": ("LL1", "p4"), "LIB1.4": ("LL1", "p5"), "LIB1.5": ("LL1", "p6"),
    "LIB2": ("LL2", "S"), "LIB2.1": ("LL2", "W"), "LIB2.2": ("LL2", "N"), "LIB2.3": ("LL2", "E"),
    "LIB2-NOT EXIT ROOM": ("LL2", "NN"),
    "LIB3": ("LL3", "S"), "LIB3.1": ("LL3", "W"), "LIB3.2": ("LL3", "N"), "LIB3.3": ("LL3", "E"),
    "LIB4": ("LL4", "S"), "LIB4.1": ("LL4", "W"), "LIB4.2": ("LL4", "N"), "LIB4.3": ("LL4", "E"),
    "LIB5.1": ("LL5", "S"), "LIB5.2": ("LL5", "W"), "LIB5.3": ("LL5", "N"), "LIB5.4": ("LL5", "E"),
    "LIB247": ("LA2", "a"), "LIB247.2": ("LA2", "b"), "LIB247.3": ("LA2", "c"),
    "SH": ("SH", "a"), "SH2": ("SH", "b"),
}
AREA_NAMES = {
    "LL1": "Love Library 1st floor", "LL2": "Love Library 2nd floor (Computing Hub)",
    "LL3": "Love Library 3rd floor", "LL4": "Love Library 4th floor", "LL5": "Love Library 5th floor (quiet)",
    "LA2": "Library Addition 2nd floor (After-Hours Study)", "SH": "Storm Hall",
}
GOOD = -67  # dBm: "good" threshold (video calls fine)


def load():
    def rd(pattern):
        frames = []
        for f in sorted(glob.glob(os.path.join(HERE, "data", pattern))):
            d = pd.read_csv(f, encoding="cp1252")
            d["collector"] = os.path.basename(f).split("_")[1].split(".")[0]
            frames.append(d)
        return pd.concat(frames, ignore_index=True)
    s, b = rd("survey_*.csv"), rd("busy_*.csv")
    s = s[s.point.isin(LABELS)].copy()
    b = b[b.point.isin(LABELS)].copy()
    for d in (s, b):
        d["area"] = d.point.map(lambda p: LABELS[p][0])
        d["pos"] = d.point.map(lambda p: LABELS[p][1])
    return s, b


def point_table(s, b):
    edu = s[s.ssid == "eduroam"]
    per_ap = edu.groupby(["point", "bssid", "band"]).rssi.mean().reset_index()
    best = per_ap.groupby("point").rssi.max().rename("best_rssi")
    best5 = per_ap[per_ap.band == "5GHz"].groupby("point").rssi.max().rename("best_5g")
    best24 = per_ap[per_ap.band == "2.4GHz"].groupby("point").rssi.max().rename("best_24g")
    n_aps = per_ap[per_ap.rssi >= -75].groupby("point").bssid.nunique().rename("aps_above_-75")
    bb = b.groupby("point").agg(busy_samples=("pkts", "size"), frames_per_s=("pkts", lambda x: x.mean() / 2.5),
                                active_devices=("clients", "mean"), data_frac=("data_pkts", "sum"))
    bb["data_frac"] = b.groupby("point").data_pkts.sum() / b.groupby("point").pkts.sum()
    t = pd.concat([best, best5, best24, n_aps, bb], axis=1).reset_index().rename(columns={"index": "point"})
    t["area"] = t.point.map(lambda p: LABELS[p][0]); t["pos"] = t.point.map(lambda p: LABELS[p][1])
    t["time"] = t.point.map(s.groupby("point").ts.min()).pipe(
        lambda x: pd.to_datetime(x, unit="s").dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles").dt.strftime("%H:%M"))
    return t


def area_table(t, b):
    g = t.groupby("area")
    a = pd.DataFrame({
        "points": g.size(),
        "median_rssi": g.best_rssi.median(),
        "worst_rssi": g.best_rssi.min(),
        "pct_good": g.best_rssi.apply(lambda x: 100 * (x >= GOOD).mean()),
        "median_5g": g.best_5g.median(),
        "active_devices": g.active_devices.mean(),
        "frames_per_s": g.frames_per_s.mean(),
    })
    # band traffic split
    b24 = b[b.channel <= 14].groupby("area").pkts.mean() / 2.5
    b5 = b[b.channel > 14].groupby("area").pkts.mean() / 2.5
    a["frames_s_24"] = b24; a["frames_s_5"] = b5
    # WiFi score 0-100: signal strength (60%) + coverage (25%) + 5 GHz availability (15%)
    sig = ((a.median_rssi + 80) / 40).clip(0, 1)
    cov = a.pct_good / 100
    g5 = ((a.median_5g + 80) / 40).clip(0, 1)
    a["wifi_score"] = (100 * (0.6 * sig + 0.25 * cov + 0.15 * g5)).round(0)
    # Busyness index 0-100 relative to the busiest area: devices (70%) + airtime traffic (30%)
    a["busy_index"] = (100 * (0.7 * a.active_devices / a.active_devices.max()
                              + 0.3 * a.frames_per_s / a.frames_per_s.max())).round(0)
    # Study score: good WiFi, not too busy
    a["study_score"] = (0.7 * a.wifi_score + 0.3 * (100 - a.busy_index)).round(0)
    a["name"] = a.index.map(AREA_NAMES)
    return a.sort_values("study_score", ascending=False)


if __name__ == "__main__":
    s, b = load()
    t = point_table(s, b)
    a = area_table(t, b)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    t.to_csv(os.path.join(HERE, "out", "points.csv"), index=False)
    a.to_csv(os.path.join(HERE, "out", "areas.csv"))
    pd.set_option("display.width", 220)
    print(t.round(1).to_string(index=False))
    print(a.round(1).to_string())
    tot24 = b[b.channel <= 14].pkts.mean(); tot5 = b[b.channel > 14].pkts.mean()
    print(f"\n2.4 GHz avg frames/2.5s {tot24:.0f} | 5 GHz {tot5:.0f} | ratio {tot24/tot5:.2f}")
    print("channels 2.4:", sorted(s[(s.ssid=='eduroam')&(s.band=='2.4GHz')].channel.unique()))
    print("unique eduroam BSSIDs:", s[s.ssid=='eduroam'].bssid.nunique())
