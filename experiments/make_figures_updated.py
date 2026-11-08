"""Generate all figures (PNG) and LaTeX/CSV tables from results/*.csv."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from common import *
from hexproc.lattice import D_EQUAL_DENSITY
from hexproc import synth, metrics

FIG = f"{RESULTS}/figures"; TAB = f"{RESULTS}/tables"
CSQ, CHX = "#1f6fb4", "#d9480f"
COL = {"square": CSQ, "hexagonal": CHX}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130, "savefig.bbox": "tight"})


def rd(name):
    return pd.read_csv(f"{RESULTS}/{name}.csv")


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=200); plt.close(fig)


def hex_polys(lat, scale=1.0):
    X, Y = lat.positions(); R = lat.spacing / np.sqrt(3) * scale
    ang = np.radians(30 + 60 * np.arange(6))
    vx, vy = R * np.cos(ang), R * np.sin(ang)
    return X, Y, np.stack([np.stack([X.ravel()[:, None] + vx, Y.ravel()[:, None] + vy], -1)])[0]


def show_hex(ax, data, lat, cmap="gray", vmin=None, vmax=None):
    X, Y, polys = hex_polys(lat)
    pc = PolyCollection(polys, array=data.ravel(), cmap=cmap, edgecolors="face", linewidths=0.35)
    if vmin is not None: pc.set_clim(vmin, vmax)
    ax.add_collection(pc); ax.set_xlim(X.min() - 1, X.max() + 1); ax.set_ylim(Y.max() + 1, Y.min() - 1)
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)


# ---------------------------------------------------------------- Fig 1 lattices
def fig_lattices():
    from skimage import data as skd
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    # square
    a = ax[0]; gx, gy = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3)); a.scatter(gx, gy, c="#999", s=18)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                a.plot([0, dx], [0, dy], c=CSQ, lw=1.6 if dx * dy == 0 else 1.6, ls="-" if dx * dy == 0 else "--")
    a.scatter([0], [0], c="k", s=40, zorder=3); a.set_title("Square: 4 neighbours at 1,\n4 diagonal at $\\sqrt{2}$ = 1.41", fontsize=9); a.set_aspect("equal"); a.axis("off")
    # hex
    a = ax[1]; d = D_EQUAL_DENSITY
    h = HexLattice(7, 7); X, Y = h.positions(); X = X - X[3, 3]; Y = Y - Y[3, 3]
    a.scatter(X, Y, c="#999", s=18)
    for ox, oy in zip(*(lambda o: (o.x, o.y))(h.ring1())):
        a.plot([0, ox], [0, oy], c=CHX, lw=1.6)
    a.scatter([0], [0], c="k", s=40, zorder=3); a.set_xlim(-3.0, 3.0); a.set_ylim(-2.4, 2.4); a.invert_yaxis()
    a.set_title(f"Hexagonal: 6 neighbours,\nall at d = {d:.3f}", fontsize=9); a.set_aspect("equal"); a.axis("off")
    # image crop on both
    im = skd.camera().astype(float) / 255.0
    crop = im[200:240, 220:260]
    a = ax[2]; a.imshow(crop, cmap="gray", interpolation="nearest"); a.set_title("Square pixels: 40×40 = 1600", fontsize=9); a.axis("off"); a.grid(False)
    a = ax[3]
    from hexproc.convert import square_to_hex
    hd, hl = square_to_hex(crop); show_hex(a, hd, hl); a.set_title(f"Hexagonal: {hl.shape[0]}×{hl.shape[1]} = {hl.n_samples}", fontsize=9)
    save(fig, "fig01_lattices")


# ------------------------------------------------------------- Fig 2/3 exp1
def fig_isotropy():
    raw = rd("exp1_isotropy_raw")
    f0 = 0.2
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), subplot_kw=None)
    panels = [("gradient", "sobel", "Sobel-type 3×3 / hex binomial+6-nbr"),
              ("gradient", "central", "Central differences (4-nbr / 6-nbr)"),
              ("smooth", "mean_small", "Small mean filter (3×3 / 7-point)")]
    for ax, (kind, op, title) in zip(axs, panels):
        for l in ("square", "hexagonal"):
            d = raw[(raw.kind == kind) & (raw.op == op) & (raw.lattice == l) & (np.isclose(raw.freq, f0))].sort_values("angle")
            ax.plot(d.angle, d.gain / d.gain.mean(), c=COL[l], label=l, lw=1.8)
        ax.set_title(f"{title}\n|k| = {f0} cycles/px"); ax.set_xlabel("grating orientation (°)"); ax.set_ylabel("gain / mean gain")
        ax.set_xticks(range(0, 181, 30))
    axs[0].legend(frameon=False)
    save(fig, "fig02_gain_vs_orientation")
    s = rd("exp1_isotropy_summary")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, kind, ops_ in zip(axs, ("gradient", "smooth"), (["sobel", "central", "dog_s1.0", "scharr"], ["mean_small", "mean_r2", "gauss_s1.0", "gauss_s1.5"])):
        for op, ls in zip(ops_, ("-", "--", ":", "-.")):
            for l in ("square", "hexagonal"):
                d = s[(s.kind == kind) & (s.op == op) & (s.lattice == l)]
                if len(d) and d.gain_mean.min() > 0.0:
                    ax.plot(d.freq, np.maximum(d.anisotropy_pct, 1e-3), c=COL[l], ls=ls, marker="o", ms=3, label=f"{op} ({"sq" if l=="square" else "hex"})")
        ax.set_yscale("log"); ax.set_xlabel("spatial frequency (cycles/px)"); ax.set_ylabel("gain anisotropy (max−min)/mean [%]")
        ax.set_title("Gradient operators" if kind == "gradient" else "Smoothing filters"); ax.legend(fontsize=6.5, ncol=2, frameon=False)
    save(fig, "fig03_anisotropy_vs_frequency")


# ------------------------------------------------------------------ Fig 4/5 exp2
def fig_edges():
    p = rd("exp2_disk_polar")
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.6), subplot_kw=dict(projection="polar"))
    for ax, op in zip(axs, ["central", "sobel", "dog_s1.0"]):
        for l in ("square", "hexagonal"):
            d = p[(p.op == op) & (p.lattice == l)].groupby("phi").mag.mean().reset_index()
            r = d.mag / d.mag.mean()
            ax.plot(np.radians(np.append(d.phi, d.phi.iloc[0])), np.append(r, r.iloc[0]), c=COL[l], label=l, lw=1.8)
        ax.set_ylim(0.8, 1.2) if op != "central" else ax.set_ylim(0.7, 1.3)
        ax.set_title(f"{op}: gradient magnitude on a disk\n(normalised, vs. edge normal direction)", fontsize=8.5)
    axs[0].legend(loc="lower left", fontsize=7, frameon=False)
    save(fig, "fig04_disk_polar_response")
    s = rd("exp2_edges_summary"); v = rd("exp2_edges_orientation")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for l in ("square", "hexagonal"):
        for op, ls in zip(["central", "sobel", "dog_s1.0"], ("-", "--", ":")):
            d = s[(s.kind == "disk") & (s.op == op) & (s.lattice == l)]
            axs[0].plot(d.noise, d.ang_err, c=COL[l], ls=ls, marker="o", ms=3, label=f"{op} ({"sq" if l=="square" else "hex"})")
            d2 = s[(s.kind == "square") & (s.op == op) & (s.lattice == l)]
            axs[1].plot(d2.noise, d2.f1, c=COL[l], ls=ls, marker="o", ms=3)
            d3 = v[(v.op == op) & (v.lattice == l)]
            axs[2].plot(d3.noise, d3.f1_std_over_angle, c=COL[l], ls=ls, marker="o", ms=3)
    axs[0].set_ylabel("mean gradient-direction error (°)"); axs[0].set_title("Disk: orientation accuracy"); axs[0].legend(fontsize=6.5, ncol=2, frameon=False)
    axs[1].set_ylabel("best F1 (rotated square)"); axs[1].set_title("Analytic-shape edge detection F1 vs noise")
    axs[2].set_ylabel("std of F1 over 18 orientations"); axs[2].set_title("Orientation sensitivity of F1")
    for a in axs: a.set_xlabel("noise σ (contrast = 1)")
    save(fig, "fig05_edge_detection")


# ------------------------------------------------------------------- Fig 6 exp3a
def fig_denoise():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, mode in zip(axs, ("spline", "jinc")):
        d = rd(f"exp3a_denoise_raw_{mode}"); d = d[(d.noise > 0) & (~d["filter"].isin(["none"]))]
        g = d.groupby(["filter", "noise", "lattice"]).psnr.mean().unstack("lattice").reset_index()
        g["delta"] = g.hexagonal - g.square
        for f, mk in zip(["mean_small", "mean_r2", "gauss_s1.0", "gauss_s1.5"], "osd^"):
            q = g[g["filter"] == f]; ax.plot(q.noise, q.delta, marker=mk, label=f)
        ax.axhline(0, c="k", lw=0.8); ax.set_xlabel("noise σ"); ax.set_title(f"reconstruction: {mode}")
        ax.set_xscale("log"); ax.set_xticks([0.02, 0.05, 0.1, 0.2]); ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2"])
    axs[0].set_ylabel("PSNR(hex) − PSNR(square)  [dB]"); axs[0].legend(frameon=False, fontsize=7)
    save(fig, "fig06_denoise_delta")


# --------------------------------------------------------------- Fig 7 rotation
def fig_rotation():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for ax, mode in zip(axs, ("spline", "jinc")):
        d = rd(f"exp3d_rotation_raw_{mode}")
        g = d.groupby(["op", "lattice"]).nrmse_pct.mean().unstack("lattice")
        order = ["identity", "gauss_s1.0", "unsharp", "sobel_mag", "dog_s1.0_mag"]
        g = g.loc[order]; x = np.arange(len(g)); w = 0.38
        ax.bar(x - w / 2, g.square, w, color=CSQ, label="square"); ax.bar(x + w / 2, g.hexagonal, w, color=CHX, label="hexagonal")
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, fontsize=7.5); ax.set_title(f"reconstruction: {mode}")
        ax.set_ylabel("rotation-equivariance error (% of output std)")
    axs[0].legend(frameon=False)
    save(fig, "fig07_rotation_equivariance")


# ---------------------------------------------------------------- Fig 8 morphology
def fig_morph():
    a = rd("exp4a_morph_raw")
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.5), sharey=True)
    for ax, rho in zip(axs, (2.0, 3.0, 4.0)):
        for l in ("square", "hexagonal"):
            d = a[(a.rho == rho) & (a.lattice == l)].groupby("angle").erode_err_pct.agg(["mean", "std"]).reset_index()
            ax.errorbar(d.angle, d["mean"], d["std"], c=COL[l], label=l, marker="o", ms=3, lw=1.4, capsize=2)
        ax.axhline(0, c="k", lw=0.8); ax.set_title(f"erosion by disk SE, ρ = {rho:g}"); ax.set_xlabel("square orientation (°)")
    axs[0].set_ylabel("area error vs exact (%)"); axs[0].legend(frameon=False)
    save(fig, "fig08_morphology_orientation")


# ----------------------------------------------------------------- Fig 9 sampling
def fig_sampling():
    r = rd("exp5a_alias_free_radius"); s = rd("exp5b_density_summary")
    fig = plt.figure(figsize=(12.5, 3.8))
    ax = fig.add_subplot(1, 3, 1, projection="polar")
    ax.plot(np.radians(r.phi_deg), r.r_square, c=CSQ, label="square"); ax.plot(np.radians(r.phi_deg), r.r_hex, c=CHX, label="hexagonal")
    ax.set_title("Largest alias-free frequency\n(cycles/px, equal density)", fontsize=8.5); ax.legend(loc="lower left", fontsize=7, frameon=False); ax.set_ylim(0, 0.75)
    for k, mode in enumerate(("spline", "jinc")):
        ax = fig.add_subplot(1, 3, 2 + k)
        for l in ("square", "hexagonal"):
            d = s[(s.recon == mode) & (s.lattice == l)]
            ax.plot(d.n_samples, d.psnr_scene, c=COL[l], marker="o", ms=3, label=l)
        ax.set_xscale("log"); ax.set_xlabel("number of samples N"); ax.set_ylabel("PSNR vs original scene (dB)")
        ax.set_title(f"Natural scenes, reconstruction: {mode}", fontsize=8.5)
    save(fig, "fig09_sampling_efficiency")


# ------------------------------------------------------------------ Fig 10 cost
def fig_cost():
    c = rd("exp6_cost"); c = c[(c["size"] == 256) & (c.impl == "generic-gather")]
    g = c.pivot(index="task", columns="lattice", values="ms").loc[["mean_small", "gauss_s1.0", "sobel", "dog_s1.0", "unsharp", "laplacian_sharpen", "erode_r2", "opening_r2"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.4)); x = np.arange(len(g)); w = 0.38
    ax.bar(x - w / 2, g.square, w, color=CSQ, label="square"); ax.bar(x + w / 2, g.hexagonal, w, color=CHX, label="hexagonal")
    ax.set_xticks(x); ax.set_xticklabels(g.index, rotation=25, fontsize=7.5); ax.set_ylabel("time per 256×256 image [ms]"); ax.legend(frameon=False)
    ax.set_title("Same generic gather-based code on both lattices")
    save(fig, "fig10_cost")


# --------------------------------------------------------------- Fig 11 qualitative
def fig_qual():
    # disk edge response (native lattices, noise 0.2)
    N = 96; rng = np.random.default_rng(5)
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.8))
    for row, op in enumerate(["sobel", "dog_s1.0"]):
        for col, l in enumerate(("square", "hexagonal")):
            lat = SquareLattice(N, N) if l == "square" else HexLattice.covering(N, N)
            X, Y = lat.positions(); sd = synth.sd_square(X, Y, 47.5, 47.5, 28, 20)
            img = synth.render(sd, 0.7) + rng.normal(0, 0.25, lat.shape)
            gx, gy = gradient_filters()[op](lat, img); mag = np.hypot(gx, gy)
            a = ax[row, col]
            if l == "square":
                a.imshow(mag, cmap="magma", vmin=0, vmax=1.0, interpolation="nearest")
            else:
                show_hex(a, mag, lat, "magma", 0, 1.0)
            a.axis("off"); a.set_title(f"{op} — {l}", fontsize=9)
        a = ax[row, 2]
        a.axis("off")
    # input panel
    a = ax[0, 2]; lat = HexLattice.covering(N, N); X, Y = lat.positions()
    sd = synth.sd_square(X, Y, 47.5, 47.5, 28, 20); show_hex(a, synth.render(sd, 0.7) + np.random.default_rng(5).normal(0, 0.25, lat.shape), lat, "gray", -0.3, 1.3)
    a.set_title("input (σ=0.25 noise, shown hex)", fontsize=9)
    ax[1, 2].axis("off")
    save(fig, "fig11_edge_maps")
    # natural-image crop: denoising
    scenes = load_scenes(("camera",)); S = Sensor(scenes["camera"]); nz = 0.1
    rng = np.random.default_rng(2); filt = smoothing_filters()["gauss_s1.0"]
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7))
    sl = (slice(200, 360), slice(200, 360))
    outs = {}
    for l in ("square", "hexagonal"):
        lat = S.lattice(l); clean = S.sample(l); noisy = clean + rng.normal(0, nz, clean.shape)
        outs[l] = (S.reconstruct(l, noisy, "jinc"), S.reconstruct(l, filt(lat, noisy), "jinc"))
    ax[0, 0].imshow(S.pre[sl], cmap="gray", vmin=0, vmax=1); ax[0, 0].set_title("reference (prefiltered scene)")
    for r, l in enumerate(("square", "hexagonal")):
        ax[r, 1].imshow(outs[l][0][sl], cmap="gray", vmin=0, vmax=1); ax[r, 1].set_title(f"{l}: noisy (σ=0.1)")
        p = metrics.psnr(outs[l][1], S.pre, S.margin)
        ax[r, 2].imshow(outs[l][1][sl], cmap="gray", vmin=0, vmax=1); ax[r, 2].set_title(f"{l}: Gaussian σ=1 → {p:.2f} dB")
    ax[1, 0].axis("off")
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([]); a.grid(False)
    save(fig, "fig12_denoise_qualitative")


# ----------------------------------------------------------------------- tables
def tex(df, name, caption, label, fmt="%.3f", colfmt=None):
    df.to_csv(f"{TAB}/{name}.csv", index=False)
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.replace("_", " ")
    df.columns = [str(c) if "$" in str(c) else str(c).replace("_", " ") for c in df.columns]
    s = df.to_latex(index=False, float_format=lambda x: fmt % x, escape=False, column_format=colfmt, na_rep="--")
    s = s.replace("[%]", "[\\%]")
    s = s.replace("\\begin{tabular}", "\\begin{tabular}", 1)
    body = "\\begin{table}[t]\n\\centering\\small\n\\caption{" + caption + "}\\label{" + label + "}\n" + s + "\\end{table}\n"
    open(f"{TAB}/{name}.tex", "w").write(body)


def tables():
    # T1 isotropy
    s = rd("exp1_isotropy_summary"); s = s[np.isclose(s.freq, 0.2)]
    t = s[["kind", "op", "lattice", "gain_mean", "anisotropy_pct", "dir_err_mean", "dir_err_max"]].copy()
    t["op"] = t["op"].str.replace("_", " "); t["lattice"] = t.lattice.str[:3]
    t.columns = ["type", "operator", "lat.", "mean gain", "aniso. [%]", "dir. err. mean [°]", "dir. err. max [°]"]
    tex(t.sort_values(["type", "operator", "lat."]), "t1_isotropy", "Directional (an)isotropy of operators on plane waves of 0.2 cycles/px sampled natively on each lattice. Gain anisotropy = (max-min)/mean over 60 orientations; lat. = sq(uare)/hex(agonal).", "tab:iso", "%.3f")
    # T2 edges
    e = rd("exp2_edges_summary"); v = rd("exp2_edges_orientation")
    d = e[(e.kind == "disk") & e.noise.isin([0.0, 0.2, 0.4])].pivot_table(index=["op", "noise"], columns="lattice", values=["ang_err"]).round(2)
    d.columns = [f"angle err {c[1][:3]}" for c in d.columns]; d = d.reset_index()
    q = e[(e.kind == "square") & e.noise.isin([0.0, 0.2, 0.4])].pivot_table(index=["op", "noise"], columns="lattice", values="f1").round(3)
    q.columns = [f"F1 {c[:3]}" for c in q.columns]; q = q.reset_index()
    vv = v[v.noise.isin([0.0, 0.2, 0.4])].pivot_table(index=["op", "noise"], columns="lattice", values="f1_std_over_angle").round(4)
    vv.columns = [f"F1 sd(angle) {c[:3]}" for c in vv.columns]; vv = vv.reset_index()
    t2 = d.merge(q, on=["op", "noise"], how="outer").merge(vv, on=["op", "noise"], how="outer")
    tex(t2, "t2_edges", "Edge detection on analytic shapes: gradient-direction error on a disk (degrees), best F1 on rotated squares, and standard deviation of F1 over square orientation. sq/hex = square/hexagonal lattice.", "tab:edges", "%.3f")
    # T3 denoise
    rows = []
    for mode in ("spline", "jinc"):
        d = rd(f"exp3a_denoise_raw_{mode}"); d = d[d.noise.isin([0.05, 0.1, 0.2]) & (d["filter"] != "none(roundtrip)")]
        g = d.groupby(["noise", "filter", "lattice"])[["psnr", "ssim"]].mean().unstack("lattice")
        for (nz, f), r in g.iterrows():
            rows.append(dict(recon=mode, noise=nz, filter=f, psnr_sq=r[("psnr", "square")], psnr_hex=r[("psnr", "hexagonal")],
                             dpsnr=r[("psnr", "hexagonal")] - r[("psnr", "square")], ssim_sq=r[("ssim", "square")], ssim_hex=r[("ssim", "hexagonal")]))
    t3 = pd.DataFrame(rows); t3["filter"] = t3["filter"].str.replace("_", " ")
    t3.columns = ["recon.", "noise", "filter", "PSNR sq", "PSNR hex", "$\\Delta$PSNR", "SSIM sq", "SSIM hex"]
    tex(t3[t3["recon."] == "jinc"], "t3_denoise_jinc", "Denoising of natural scenes (mean of 6 scenes x 3 noise seeds), isotropic-jinc reconstruction onto the evaluation grid. $\\Delta$PSNR = hex - square (dB).", "tab:den-jinc", "%.3f")
    tex(t3[t3["recon."] == "spline"], "t3_denoise_spline", "As Table~\\ref{tab:den-jinc} but with cubic-spline reconstruction.", "tab:den-spline", "%.3f")
    # roundtrip control
    rt = []
    for mode in ("spline", "jinc"):
        d = rd(f"exp3a_denoise_raw_{mode}"); d = d[d["filter"] == "none(roundtrip)"].groupby("lattice").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean")).reset_index(); d["recon"] = mode; rt.append(d)
    rt = pd.concat(rt)[["recon", "lattice", "psnr", "ssim"]]; rt.to_csv(f"{TAB}/t_roundtrip.csv", index=False)
    # T4 sharpen: independently tuned best settings plus matched-amount comparisons.
    rows, matched_rows = [], []
    for mode in ("spline", "jinc"):
        d = rd(f"exp3b_sharpen_raw_{mode}")
        g = d.groupby(["blur", "op", "amount", "lattice"])[["psnr", "ssim"]].mean().reset_index()
        for (b, op), q in g.groupby(["blur", "op"]):
            if op == "none":
                continue
            best = {}
            for l, qq in q.groupby("lattice"):
                i = qq.psnr.idxmax(); best[l] = qq.loc[i]
            ranges = {l: (qq.amount.min(), qq.amount.max()) for l, qq in q.groupby("lattice")}
            rows.append(dict(recon=mode, blur=b, op=op,
                             best_amt_sq=best["square"].amount, psnr_sq=best["square"].psnr,
                             best_amt_hex=best["hexagonal"].amount, psnr_hex=best["hexagonal"].psnr,
                             best_at_boundary_sq=bool(np.isclose(best["square"].amount, ranges["square"][0]) or np.isclose(best["square"].amount, ranges["square"][1])),
                             best_at_boundary_hex=bool(np.isclose(best["hexagonal"].amount, ranges["hexagonal"][0]) or np.isclose(best["hexagonal"].amount, ranges["hexagonal"][1])),
                             d=best["hexagonal"].psnr - best["square"].psnr,
                             ssim_sq=best["square"].ssim, ssim_hex=best["hexagonal"].ssim))
            # Only amounts present for both lattices count as matched comparisons.
            wide = q.pivot(index="amount", columns="lattice", values=["psnr", "ssim"])
            for amount, r in wide.iterrows():
                if pd.isna(r.get(("psnr", "square"))) or pd.isna(r.get(("psnr", "hexagonal"))):
                    continue
                matched_rows.append(dict(recon=mode, blur=b, op=op, amount=amount,
                                         psnr_sq=r[("psnr", "square")], psnr_hex=r[("psnr", "hexagonal")],
                                         delta_psnr=r[("psnr", "hexagonal")] - r[("psnr", "square")],
                                         ssim_sq=r[("ssim", "square")], ssim_hex=r[("ssim", "hexagonal")]))
    t4 = pd.DataFrame(rows); t4.to_csv(f"{TAB}/t4_sharpen_all.csv", index=False)
    pd.DataFrame(matched_rows).to_csv(f"{TAB}/t4_sharpen_same_amount_all.csv", index=False)
    t4j = t4[t4.recon == "jinc"].drop(columns="recon").copy()
    t4j["op"] = t4j.op.str.replace("_", " ")
    t4j = t4j[["blur", "op", "best_amt_sq", "psnr_sq", "best_amt_hex", "psnr_hex",
               "best_at_boundary_sq", "best_at_boundary_hex", "d", "ssim_sq", "ssim_hex"]]
    t4j.columns = ["blur $\\sigma_b$", "operator", "amt. sq", "PSNR sq", "amt. hex", "PSNR hex",
                   "sq boundary?", "hex boundary?", "$\\Delta$PSNR", "SSIM sq", "SSIM hex"]
    tex(t4j, "t4_sharpen_jinc", "Sharpening of blurred scenes: best grid-tested amount per lattice (by PSNR), mean over scenes, jinc reconstruction. Boundary flags indicate that the best tested amount lies at a sweep limit and is not a confirmed optimum.", "tab:sharp", "%.3f")
    # T5 rotation
    rows = []
    for mode in ("spline", "jinc"):
        d = rd(f"exp3d_rotation_raw_{mode}"); g = d.groupby(["op", "lattice"]).nrmse_pct.mean().unstack("lattice")
        for op, r in g.iterrows(): rows.append(dict(recon=mode, op=op, sq=r["square"], hexa=r["hexagonal"], ratio=r["hexagonal"] / r["square"]))
    t5 = pd.DataFrame(rows); t5.to_csv(f"{TAB}/t5_rotation_all.csv", index=False)
    t5 = t5.rename(columns={"recon": "recon.", "op": "pipeline", "sq": "square [%]", "hexa": "hex [%]", "ratio": "hex/sq"}); t5["pipeline"] = t5.pipeline.str.replace("_", " ")
    tex(t5, "t5_rotation", "Rotation-equivariance error (RMSE of op(rot(I)) vs rot(op(I)), as \\% of the std of the output, mean over 6 scenes and 11 angles). `identity' is the sampling+reconstruction control.", "tab:rot", "%.2f")
    # T6 strong-edge vs flat-region separability (not conventional edge-detection accuracy).
    rows = []
    for mode in ("spline", "jinc"):
        d = rd(f"exp3c_edges_raw_{mode}"); g = d.groupby(["op", "noise", "lattice"]).auc.mean().unstack("lattice").reset_index(); g["recon"] = mode; rows.append(g)
    t6 = pd.concat(rows); t6.to_csv(f"{TAB}/t6_strong_edge_flat_separability_all.csv", index=False)
    # T7 morphology
    m = rd("exp4a_morph_summary"); m = m[["lattice", "rho", "erode_bias", "erode_rms", "erode_sd_angle", "dilate_bias", "dilate_rms", "dilate_sd_angle"]]
    m["lattice"] = m.lattice.str[:3]; m.columns = ["lat.", "$\\rho$", "erode bias", "erode RMS", "erode sd(angle)", "dilate bias", "dilate RMS", "dilate sd(angle)"]
    tex(m, "t7_morph", "Area error (\\%) of erosion/dilation of a rotated square by a disk of radius $\\rho$ (19 orientations x 6 positions); sd(angle) is the orientation-induced spread.", "tab:morph", "%.2f")
    b = rd("exp4b_noise_summary"); b = b.pivot_table(index=["shape", "se", "noise_p"], columns="lattice", values="iou").reset_index()
    b.columns = ["shape", "SE", "flip prob.", "IoU hex", "IoU sq"]
    b["SE"] = b["SE"].replace({
        "nearest_neighbour_7_vs_5": "native NN (5 sq / 7 hex)",
        "r2_matched": "matched r=2 (13 each)",
    })
    b = b[["shape", "SE", "flip prob.", "IoU sq", "IoU hex"]]
    tex(b, "t8_morph_noise", "Salt-and-pepper removal by opening followed by closing: IoU with the clean shape, reported separately for disks and rotated squares. Native nearest-neighbour support uses 5 square taps and 7 hexagonal taps (not physically matched); the radius-2 comparison uses 13 taps on each lattice.", "tab:morph-noise", "%.3f")
    # T9 sampling and cost
    a = rd("exp5a_alias_summary"); tex(a.round(4), "t9_alias", "Brillouin-zone geometry of the two lattices at equal sample density (cycles per pixel pitch).", "tab:alias", "%.4f")
    c = rd("exp6_cost"); c.to_csv(f"{TAB}/t10_cost.csv", index=False)
    p = rd("exp5c_planewave_summary").pivot_table(index="freq", columns=["recon", "lattice"], values="mean")
    p.columns = [f"{a} {'sq' if b=='square' else 'hex'}" for a, b in p.columns]; p = p.reset_index().rename(columns={"freq": "$f$ [cyc/px]"})
    tex(p[["$f$ [cyc/px]", "spline sq", "spline hex", "jinc sq", "jinc hex"]], "t11_planewave", "RMSE of reconstructing unit-amplitude plane waves (mean over 36 orientations) from samples on each lattice (equal density), for the cubic spline and the isotropic jinc kernel.", "tab:planewave", "%.4f")


if __name__ == "__main__":
    failures = []
    for fn in (fig_lattices, fig_isotropy, fig_edges, fig_denoise, fig_rotation, fig_morph, fig_sampling, fig_cost, fig_qual, tables):
        try:
            fn(); print("ok", fn.__name__)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", fn.__name__, ex)
            failures.append((fn.__name__, repr(ex)))
    if failures:
        summary = "; ".join(f"{name}: {error}" for name, error in failures)
        raise SystemExit(f"Figure/table generation failed in {len(failures)} step(s): {summary}")
