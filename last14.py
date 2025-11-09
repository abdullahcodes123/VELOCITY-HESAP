#!/usr/bin/env python3
import os, math, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns

# =========================
# Parametreler
# =========================
FPS = 60.0                         # video 60 fps
ARENA_X_CM = 36.0
ARENA_Y_CM = 22.0
BIN_SIZE_CM = 1.0                  # 1 cm x 1 cm grid
SCORE_THRESH = 0.0                 # bodypart güven eşiği
MAX_SPEED_CAP = 40.0               # cm/s üst limit (teleport güvenliği)
WINDOW_FRAMES = 60                 # 1 saniye penceresi

# Histogram ve yüzdelik tablo: 1'er cm/s ve 0–12 cm/s
HIST_BIN_WIDTH = 1.0
MAX_HIST_X = 12.0

BASE_ROOT = os.path.expanduser("~/Desktop/SLEAP_ANALYSIS/MOVEMENT_HEAT_MAP")
COND_FOLDERS = {
    "mozart": os.path.join(BASE_ROOT, "mozart"),
    "whitenoise": os.path.join(BASE_ROOT, "whitenoise"),
}
OUT_DIR = os.path.join(BASE_ROOT, "velocity_1s_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# Yardımcılar
# =========================
def load_all_csv_paths(folder_path):
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(".csv")]
    files.sort()
    return [os.path.join(folder_path, f) for f in files]

def find_most_reliable_bodypart(df, threshold=SCORE_THRESH):
    bodyparts = sorted({
        col.split(".")[0]
        for col in df.columns
        if col.endswith(".score") and col != "instance.score"
    })
    if not bodyparts:
        raise ValueError("Bodypart kolonları bulunamadı ('.score').")
    best_bp, best_pct = None, -1.0
    df2 = df.copy()
    df2["track"] = df2["track"].astype(str)
    for bp in bodyparts:
        sc = f"{bp}.score"
        if sc not in df2.columns:
            continue
        tmp = df2[["track", sc]].dropna()
        tmp["ok"] = tmp[sc] > threshold
        pct = tmp.groupby("track")["ok"].mean().mean() * 100.0
        if pct > best_pct:
            best_pct = pct
            best_bp = bp
    if best_bp is None:
        raise ValueError("Uygun bodypart bulunamadı.")
    return best_bp

def get_track_xy(df, track_label, bodypart, threshold=SCORE_THRESH):
    df = df.copy()
    df["track"] = df["track"].astype(str)
    t = df[df["track"] == track_label].copy()
    xcol, ycol, scol = f"{bodypart}.x", f"{bodypart}.y", f"{bodypart}.score"
    needed = ["frame_idx", xcol, ycol, scol]
    for c in needed:
        if c not in t.columns:
            return pd.DataFrame(columns=["frame_idx", "x_px", "y_px"])
    t = t[needed].rename(columns={xcol: "x_px", ycol: "y_px", scol: "score"})
    t = t[t["score"] > threshold]
    t = t.dropna(subset=["frame_idx", "x_px", "y_px"])
    t = t.sort_values("frame_idx").reset_index(drop=True)
    return t[["frame_idx", "x_px", "y_px"]]

def compute_px_to_cm_and_origin(track0, track1, arena_x=ARENA_X_CM, arena_y=ARENA_Y_CM):
    if len(track0)==0 and len(track1)==0:
        raise ValueError("Kalibrasyon için veri yok.")
    if len(track1)>0:
        all_x = np.concatenate([track0["x_px"].to_numpy(), track1["x_px"].to_numpy()])
        all_y = np.concatenate([track0["y_px"].to_numpy(), track1["y_px"].to_numpy()])
    else:
        all_x = track0["x_px"].to_numpy()
        all_y = track0["y_px"].to_numpy()
    x_min, x_max = np.nanmin(all_x), np.nanmax(all_x)
    y_min, y_max = np.nanmin(all_y), np.nanmax(all_y)
    span_x = x_max - x_min
    span_y = y_max - y_min
    if span_x <= 0 or span_y <= 0:
        raise ValueError("Piksel span sıfır; kalibrasyon yapılamadı.")
    sx = arena_x / span_x
    sy = arena_y / span_y
    return sx, sy, x_min, y_min

def to_cm(track_df, sx, sy, x_min, y_min):
    if len(track_df)==0:
        return track_df
    t = track_df.copy()
    t["x_cm"] = (t["x_px"] - x_min) * sx
    t["y_cm"] = (t["y_px"] - y_min) * sy
    return t[["frame_idx", "x_cm", "y_cm"]]

def first_index_at_or_after(frames, target):
    idx = np.searchsorted(frames, target, side="left")
    if idx >= len(frames):
        return None
    return idx

def compute_1s_window_speeds(track_df_cm, fps=FPS, window_frames=WINDOW_FRAMES, cap=MAX_SPEED_CAP):
    out_rows = []
    if len(track_df_cm) < 2:
        return pd.DataFrame(columns=["start_frame","end_frame","speed_cm_s","x_mid","y_mid"])
    df = track_df_cm.dropna().sort_values("frame_idx").reset_index(drop=True)
    fr = df["frame_idx"].to_numpy().astype(int)
    x = df["x_cm"].to_numpy()
    y = df["y_cm"].to_numpy()

    start0 = int(fr[0])
    end_last = int(fr[-1])
    starts = list(range(start0, end_last - window_frames + 1, window_frames))

    for s in starts:
        i = first_index_at_or_after(fr, s)
        if i is None:
            break
        target = s + window_frames
        j = first_index_at_or_after(fr, target)
        if j is None:
            break

        dt_frames = fr[j] - fr[i]
        if dt_frames <= 0:
            continue
        dt_sec = dt_frames / fps
        dist = math.hypot(x[j]-x[i], y[j]-y[i])  # cm
        speed = dist / dt_sec                    # cm/s

        if not np.isfinite(speed) or speed <= 0:
            continue
        if speed > cap:
            continue

        x_mid = 0.5*(x[i]+x[j])
        y_mid = 0.5*(y[i]+y[j])
        out_rows.append((fr[i], fr[j], speed, x_mid, y_mid))

    return pd.DataFrame(out_rows, columns=["start_frame","end_frame","speed_cm_s","x_mid","y_mid"])

def clip_by_3sd(series):
    v = series.to_numpy()
    v = v[np.isfinite(v)]
    if v.size < 5:
        return np.nan
    mu = np.nanmean(v)
    sd = np.nanstd(v, ddof=1)
    thr = mu + 3*sd
    return thr

def per_track_heatmap(windows_df, arena_x=ARENA_X_CM, arena_y=ARENA_Y_CM, bin_size=BIN_SIZE_CM):
    nx = int(math.ceil(arena_x/bin_size))
    ny = int(math.ceil(arena_y/bin_size))
    sum_mat = np.zeros((ny, nx), float)
    cnt_mat = np.zeros((ny, nx), float)
    for _, r in windows_df.iterrows():
        xi, yi, vi = r["x_mid"], r["y_mid"], r["speed_cm_s"]
        if not (np.isfinite(xi) and np.isfinite(yi) and np.isfinite(vi)):
            continue
        bx = int(xi // bin_size); by = int(yi // bin_size)
        if 0 <= bx < nx and 0 <= by < ny:
            sum_mat[by, bx] += vi
            cnt_mat[by, bx] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_mat = np.where(cnt_mat>0, sum_mat/cnt_mat, np.nan)
    return mean_mat

def save_heatmap_equal_weight(mean_stack, cond, vmin=0.0, vmax=None):
    if mean_stack.ndim == 2:
        final_map = mean_stack
    else:
        valid = np.isfinite(mean_stack)
        sums = np.nansum(np.where(valid, mean_stack, 0.0), axis=2)
        counts = np.sum(valid, axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            final_map = np.where(counts>0, sums/counts, np.nan)

    if vmax is None:
        vals = final_map[np.isfinite(final_map)]
        if vals.size > 0:
            vmax = np.nanpercentile(vals, 95)
        else:
            vmax = 5.0

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    extent = [0, ARENA_X_CM, 0, ARENA_Y_CM]
    im = ax.imshow(final_map, origin="lower", extent=extent, aspect="auto",
                   cmap="viridis", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Mean speed (cm/s)")
    ax.set_xlabel("X (cm)"); ax.set_ylabel("Y (cm)")
    ax.set_title(f"Velocity heatmap (1-s windows, equal-weight) — {cond}")
    plt.tight_layout()
    outpath = os.path.join(OUT_DIR, f"velocity_1s_heatmap_{cond}.png")
    plt.savefig(outpath, dpi=220); plt.close()
    print(f"[saved] {outpath}")

# --------- Histogram ve tablo yardımcıları ---------
def compute_mean_hist(track_speeds, bins):
    """
    Eşit ağırlıklı ortalama histogram (yüzde). Her track normalize edilir, sonra ortalama alınır.
    """
    if not track_speeds:
        return None, False
    all_hists = []
    lo, hi = bins[0], bins[-1]
    for v in track_speeds:
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        v = v[(v >= lo) & (v <= hi)]  # 0–12 aralığına kırp
        if v.size == 0:
            continue
        h, _ = np.histogram(v, bins=bins)
        s = h.sum()
        if s == 0:
            continue
        all_hists.append(h / s)
    if not all_hists:
        return None, False
    mean_hist = np.mean(np.stack(all_hists, axis=0), axis=0)
    return mean_hist, True

def save_hist_equal_weight(track_speeds, cond, bin_width=HIST_BIN_WIDTH, max_x=MAX_HIST_X):
    bins = np.arange(0.0, max_x + bin_width, bin_width)  # 0–12, 1'erlik
    mean_hist, ok = compute_mean_hist(track_speeds, bins)
    if not ok:
        return None, None

    centers = 0.5*(bins[:-1]+bins[1:])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(centers, mean_hist*100.0, width=bin_width*0.9, edgecolor="black")
    ax.set_xlabel("Speed (cm/s)")
    ax.set_ylabel("Frequency (%)")
    ax.set_title(f"Velocity distribution (1-s, equal-weight, 0–12 cm/s) — {cond}")
    ax.set_xlim(0, max_x)
    plt.tight_layout()
    outpath = os.path.join(OUT_DIR, f"velocity_1s_hist_{cond}.png")
    plt.savefig(outpath, dpi=220); plt.close()
    print(f"[saved] {outpath}")
    return bins, mean_hist

def write_hist_table_csv(cond, bins, mean_hist):
    """
    Koşul başına CSV: bin_low, bin_high, center_cm_s, percent (sadece 0–12)
    """
    if bins is None or mean_hist is None:
        return
    df = pd.DataFrame({
        "bin_low_cm_s": bins[:-1],
        "bin_high_cm_s": bins[1:],
        "center_cm_s": 0.5*(bins[:-1]+bins[1:]),
        "percent": (mean_hist*100.0)
    })
    outpath = os.path.join(OUT_DIR, f"velocity_1s_hist_table_{cond}.csv")
    df.to_csv(outpath, index=False)
    print(f"[saved] {outpath}")

def write_combined_hist_table_csv(bins, hist_by_cond):
    """
    Tek CSV’de karşılaştırma: bin_low, bin_high, center, mozart_percent, whitenoise_percent (0–12)
    """
    if bins is None or not hist_by_cond:
        return
    df = pd.DataFrame({
        "bin_low_cm_s": bins[:-1],
        "bin_high_cm_s": bins[1:],
        "center_cm_s": 0.5*(bins[:-1]+bins[1:])
    })
    for cond, mh in hist_by_cond.items():
        if mh is None:
            continue
        df[f"{cond}_percent"] = (mh*100.0)
    outpath = os.path.join(OUT_DIR, "velocity_1s_hist_table_combined.csv")
    df.to_csv(outpath, index=False)
    print(f"[saved] {outpath}")

# --------- KDE (horn) kombine grafiği ---------
def speeds_concat_0_max(track_speeds, max_x=MAX_HIST_X):
    arrs = []
    for v in track_speeds:
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        v = v[(v >= 0.0) & (v <= max_x)]  # 0–12 aralığına kırp
        if v.size:
            arrs.append(v)
    if not arrs:
        return np.array([])
    return np.concatenate(arrs, axis=0)

def save_combined_kde(mozart_speeds, whitenoise_speeds, max_x=MAX_HIST_X):
    moz = speeds_concat_0_max(mozart_speeds, max_x=max_x)
    wno = speeds_concat_0_max(whitenoise_speeds, max_x=max_x)
    if moz.size == 0 and wno.size == 0:
        print("[warn] combined KDE için veri yok")
        return
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    if wno.size:
        sns.kdeplot(x=wno, ax=ax, label="White noise", lw=2, fill=False, clip=(0, max_x))
    if moz.size:
        sns.kdeplot(x=moz, ax=ax, label="Mozart", lw=2, fill=False, clip=(0, max_x))
    ax.set_xlim(0, max_x)
    ax.set_xlabel("Speed (cm/s)")
    ax.set_ylabel("Density")
    ax.set_title("Velocity KDE (1-s windows) — Mozart vs White noise (0–12 cm/s)")
    ax.legend()
    plt.tight_layout()
    outpath = os.path.join(OUT_DIR, "velocity_1s_kde_combined.png")
    plt.savefig(outpath, dpi=240); plt.close()
    print(f"[saved] {outpath}")

# =========================
# Ana akış (koşul işleme)
# =========================
def process_condition(cond_name, cond_folder):
    csv_paths = load_all_csv_paths(cond_folder)
    if not csv_paths:
        print(f"[warn] no CSV in {cond_folder}")
        return None

    per_track_maps = []
    per_track_speeds = []

    for p in csv_paths:
        df = pd.read_csv(p)
        if "track" not in df.columns or "frame_idx" not in df.columns:
            print(f"[skip] missing cols in {p}")
            continue

        bp = find_most_reliable_bodypart(df, threshold=SCORE_THRESH)

        t0 = get_track_xy(df, "track_0", bp, threshold=SCORE_THRESH)
        t1 = get_track_xy(df, "track_1", bp, threshold=SCORE_THRESH)

        if len(t0)==0 and len(t1)==0:
            continue

        sx, sy, x_min, y_min = compute_px_to_cm_and_origin(
            t0 if len(t0) else t1,
            t1 if len(t1) else t0,
            ARENA_X_CM, ARENA_Y_CM
        )
        t0c = to_cm(t0, sx, sy, x_min, y_min)
        t1c = to_cm(t1, sx, sy, x_min, y_min)

        for tc in [t0c, t1c]:
            if len(tc)==0:
                continue
            win = compute_1s_window_speeds(tc, fps=FPS, window_frames=WINDOW_FRAMES, cap=MAX_SPEED_CAP)
            if len(win)==0:
                continue

            thr = clip_by_3sd(win["speed_cm_s"])
            if np.isfinite(thr):
                win.loc[win["speed_cm_s"] > thr, "speed_cm_s"] = np.nan

            per_track_speeds.append(win["speed_cm_s"].to_numpy())
            hmap = per_track_heatmap(win, ARENA_X_CM, ARENA_Y_CM, BIN_SIZE_CM)
            per_track_maps.append(hmap)

    if not per_track_maps:
        print(f"[warn] no track maps for {cond_name}")
        return None

    H, W = per_track_maps[0].shape
    stack = np.stack(per_track_maps, axis=2)

    save_heatmap_equal_weight(stack, cond_name, vmin=0.0, vmax=None)

    # Histogram + tablo (1'er cm/s, 0–12 cm/s)
    bins, mean_hist = save_hist_equal_weight(per_track_speeds, cond_name,
                                             bin_width=HIST_BIN_WIDTH, max_x=MAX_HIST_X)
    write_hist_table_csv(cond_name, bins, mean_hist)

    # Sayısal özet
    write_numeric_summary(cond_name, per_track_speeds)

    return {
        "cond": cond_name,
        "speeds": per_track_speeds
    }

def write_numeric_summary(cond, track_speeds):
    lines = []
    lines.append(f"Condition: {cond}")
    lines.append(f"Tracks with data: {len(track_speeds)}")
    per_track_means = []
    per_track_medians = []
    for v in track_speeds:
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        per_track_means.append(np.mean(v))
        per_track_medians.append(np.median(v))
    if per_track_means:
        lines.append(f"Mean of track means (cm/s):    {np.mean(per_track_means):.3f}")
        lines.append(f"Median of track medians (cm/s):{np.median(per_track_medians):.3f}")
        lines.append(f"IQR of track means (cm/s):     {np.percentile(per_track_means,75)-np.percentile(per_track_means,25):.3f}")
    else:
        lines.append("No valid speeds.")

    outpath = os.path.join(OUT_DIR, f"velocity_1s_summary_{cond}.txt")
    with open(outpath, "w") as f:
        f.write("\n".join(lines))
    print(f"[saved] {outpath}")

def main():
    results = {}
    for cond, folder in COND_FOLDERS.items():
        res = process_condition(cond, folder)
        if res is not None:
            results[cond] = res

    # İki koşul birlikte varsa: KDE grafiği + kombine yüzdelik tablo (0–12)
    if "mozart" in results and "whitenoise" in results:
        save_combined_kde(results["mozart"]["speeds"], results["whitenoise"]["speeds"], max_x=MAX_HIST_X)

        bins = np.arange(0.0, MAX_HIST_X + HIST_BIN_WIDTH, HIST_BIN_WIDTH)
        # Ortalamaları tekrar hesapla ki aynı tablodalar
        moz_mh, ok1 = compute_mean_hist(results["mozart"]["speeds"], bins)
        wno_mh, ok2 = compute_mean_hist(results["whitenoise"]["speeds"], bins)
        hist_map = {
            "mozart": moz_mh if ok1 else None,
            "whitenoise": wno_mh if ok2 else None
        }
        write_combined_hist_table_csv(bins, hist_map)
    else:
        print("[info] Combined outputs atlanıyor: iki koşul birlikte bulunamadı.")

if __name__ == "__main__":
    main()
