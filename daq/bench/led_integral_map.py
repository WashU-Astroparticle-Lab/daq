"""Light per pulse (the integral of the photodiode signal) over ON time x current, with interpolation.

    python -m daq.bench.led_integral_map data/led_pulse_sweep/led_pulse_sweep_20261208_*.csv --out plots/integral
    python -m daq.bench.led_integral_map data/led_pulse_sweep/led_pulse_sweep_20261208_*.csv --on-us 75 --ma 250

Input: the per-run CSVs written by led_pulse_sweep.py (only kind == "grid" rows are used).
Output: two CSV tables and four figures (PNG + PDF) in --out.

What is integrated: the photodiode voltage over one pulse, after subtracting the pre-trigger baseline,
from the TTL edge to the end of the record (so the turn-off flash and tail are included). Units are
mV*us on this photodiode + resistor (relative: the resistor value is not recorded). Each measured
value is the median over OFF times >= 10 ms of the per-setting mean over 16-50 pulses.

How it interpolates. A plain 2-D interpolation of the grid smears the sharp edge where light stops
(ON shorter than the delay gives no light), so this uses the physics the sweep showed instead:

    integral(ON, I) = L(I) * max(ON - d(I) + delta(I), 0)

    L(I)      steady light level at that current (mV), ~2.5 mV per mA
    d(I)      delay from the TTL edge to the light (us), ~37 us * (I / 100 mA)^-0.89
    delta(I)  a few us of extra light from the turn-off flash and tail (3-9 us)

L, d and delta are fitted at each measured current and interpolated smoothly between currents
(L and d on log-log axes, delta on a log-current axis). Checked by hiding measured settings and
predicting them back: within 1 % where ON >= 3x the delay, typically 0.1-0.3 % overall, worse
(tens of %) right at the edge where ON is only just longer than the delay. Valid for 5.62 mA - 1 A
and 2 - 1000 us, OFF >= 10 ms (shorter OFF times shorten the delay by up to ~12 %).
"""

import argparse
import csv
from pathlib import Path

import numpy as np

OUT = Path("plots") / "integral"
LIT_V = 2e-3


def r6(x):
    return float(f"{float(x):.6g}")


def load(paths):
    """Measured grid: currents (A), ON times (us), integral (mV*us), noise, lit flag, delay (us)."""
    import glob

    rows = []
    # expand wildcards here: PowerShell passes "run_*.csv" through to Python unexpanded
    paths = [m for p in paths for m in (sorted(glob.glob(str(p))) if any(c in str(p) for c in "*?[") else [p])]
    if not paths:
        raise FileNotFoundError("no CSV files given or matched")
    for p in paths:
        with open(p, newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r["kind"] == "grid"]
    f = lambda r, k: float(r[k]) if r[k] not in ("", "nan") else np.nan
    C = np.array(sorted({r6(f(r, "current_a")) for r in rows}))
    O = np.array(sorted({r6(f(r, "on_s")) for r in rows})) * 1e6
    A = np.full((len(C), len(O)), np.nan)
    N, D = A.copy(), A.copy()
    lit = np.zeros(A.shape, bool)
    for i, c in enumerate(C):
        for j, o in enumerate(O):
            sel = [r for r in rows if r6(f(r, "current_a")) == c and r6(f(r, "on_s") * 1e6) == r6(o)
                   and f(r, "off_s") >= 10e-3]
            A[i, j] = np.median([f(r, "area_vs_mean") for r in sel]) * 1e9
            # spread of one pulse / sqrt(pulses) = uncertainty of the mean
            N[i, j] = np.median([f(r, "area_vs_std") / np.sqrt(f(r, "segments")) for r in sel]) * 1e9
            lr = [r for r in sel if f(r, "plateau_v_mean") > LIT_V]
            lit[i, j] = len(lr) > len(sel) / 2
            if lr:
                D[i, j] = np.median([f(r, "delay_s_mean") for r in lr]) * 1e6
    return C, O, A, N, lit, D


def fit_current(O, a_row, lit_row, d_row, use=None):
    """Fit L and delta at one current (delay = measured median). NaN if too few clean points."""
    use = np.ones(len(O), bool) if use is None else use
    d = np.nanmedian(d_row) if np.isfinite(d_row).any() else np.nan
    js = [j for j in range(len(O)) if use[j] and lit_row[j] and O[j] >= 1.5 * d]
    if not js:
        return np.nan, d, np.nan
    if len(js) == 1:
        j = js[0]
        return a_row[j] / (O[j] - d), d, 0.0
    X = np.array([[O[j] - d, 1.0] for j in js])
    (L, b), *_ = np.linalg.lstsq(X, a_row[js], rcond=None)
    return L, d, b / L


class Model:
    """integral(ON, I) = L(I) * max(ON - d(I) + delta(I), 0), parameters interpolated over current."""

    def __init__(self, C, L, d, delta):
        ok = np.isfinite(L) & np.isfinite(d) & np.isfinite(delta)
        self.C, self.L, self.d, self.delta = C[ok], L[ok], d[ok], delta[ok]
        self.lc = np.log10(self.C)

    def params(self, current_a):
        x = np.log10(np.asarray(current_a, float))
        L = 10 ** np.interp(x, self.lc, np.log10(self.L), left=np.nan, right=np.nan)
        d = 10 ** np.interp(x, self.lc, np.log10(self.d), left=np.nan, right=np.nan)
        de = np.interp(x, self.lc, self.delta, left=np.nan, right=np.nan)
        return L, d, de

    def __call__(self, on_us, current_a):
        L, d, de = self.params(current_a)
        return L * np.maximum(np.asarray(on_us, float) - d + de, 0.0)


def build(paths):
    C, O, A, N, lit, D = load(paths)
    P = np.array([fit_current(O, A[i], lit[i], D[i]) for i in range(len(C))])
    return C, O, A, N, lit, D, Model(C, *P.T), P


def leave_out_errors(C, O, A, lit, D, P):
    """% error predicting each lit setting with its whole current row hidden (interpolating currents)."""
    err = np.full(A.shape, np.nan)
    for i in range(1, len(C) - 1):
        keep = np.array([k != i for k in range(len(C))])
        m = Model(C[keep], *P[keep].T)
        for j in range(len(O)):
            if lit[i, j] and A[i, j] > 0:
                err[i, j] = (m(O[j], C[i]) / A[i, j] - 1) * 100
    return err


def write_tables(C, O, A, N, lit, P, err):
    hdr = ["current_mA \\ ON_us"] + [f"{o:g}" for o in O]
    with open(OUT / "TABLE_integral_mVus_by_current_and_on_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["# light per pulse, mV*us (median over OFF >= 10 ms); 'no light' = below noise"])
        w.writerow(hdr)
        for i, c in enumerate(C):
            w.writerow([f"{c * 1e3:g}"] + [f"{A[i, j]:.4g}" if lit[i, j] else "no light" for j in range(len(O))])
        w.writerow([])
        w.writerow(["# uncertainty of each value above (mV*us): pulse-to-pulse spread / sqrt(number of pulses)"])
        w.writerow(hdr)
        for i, c in enumerate(C):
            w.writerow([f"{c * 1e3:g}"] + [f"{N[i, j]:.3g}" for j in range(len(O))])
    with open(OUT / "TABLE_integral_model_parameters.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["current_mA", "L_steady_level_mV", "d_delay_us", "delta_extra_us",
                    "check_error_hiding_this_current_median_pct", "check_error_max_pct"])
        for i, c in enumerate(C):
            e = err[i][np.isfinite(err[i])]
            w.writerow([f"{c * 1e3:g}"] + [f"{v:.4g}" if np.isfinite(v) else "" for v in P[i]]
                       + ([f"{np.median(abs(e)):.2g}", f"{abs(e).max():.2g}"] if len(e) else ["", ""]))


def _style(plt, LinearSegmentedColormap):
    """Plot style (one-hue blue/orange ramps, light grid) and the helpers the figures share."""
    import types
    RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
            "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
    ORANGE = ["#fde7d9", "#fcd0b4", "#f9b38c", "#f69564", "#f47230", "#d95b1b", "#b74710", "#8f370c", "#6b2908"]
    SEQ = LinearSegmentedColormap.from_list("blue_seq", RAMP)
    SEQ.set_bad("#efefef")
    SEQ2 = LinearSegmentedColormap.from_list("orange_seq", ORANGE)
    SEQ2.set_bad("#efefef")
    INK, INK2, GRID, AXIS, NOM = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ec4647"
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "lines.linewidth": 1.5, "figure.dpi": 130,
    })

    def ordinal(n):
        idx = np.linspace(3, len(RAMP) - 1, n).round().astype(int)
        return [RAMP[i] for i in idx]

    def number_map(fig, ax, data, labels, cmap, norm, cbar_label, title, rows, cols, xlab, ylab, outline=()):
        """Heat map with the value written in every cell; NaN cells grey with their label."""
        im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, norm=norm, aspect="auto", origin="lower")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                dark = np.isfinite(v) and norm(v) > 0.6
                ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=7.5 if np.isfinite(v) else 6.5,
                        color="white" if dark else (INK if np.isfinite(v) else INK2))
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for (i, j) in outline:
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=INK, lw=2, zorder=5))
        ax.set(xlabel=xlab, ylabel=ylab, title=title)
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label(cbar_label, color=INK2)
        cb.outline.set_visible(False)

    def save(fig, name, note=None):
        if note:
            fig.text(0.01, -0.01, note, fontsize=7.5, color=INK2, ha="left", va="top")
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
        (OUT / "pdf").mkdir(exist_ok=True)
        fig.savefig(OUT / "pdf" / f"{name}.pdf", bbox_inches="tight")      # vector: zoom without blur
        plt.close(fig)
        print("wrote", OUT / f"{name}.png")

    return types.SimpleNamespace(SEQ=SEQ, SEQ2=SEQ2, INK=INK, INK2=INK2, NOM=NOM,
                                 ordinal=ordinal, number_map=number_map, save=save)


def figures(C, O, A, lit, D, model, err):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

    psp = _style(plt, LinearSegmentedColormap)

    rows = [f"{c * 1e3:g}" for c in C]
    cols = [f"{o:g}" for o in O]
    nom = [(list(C).index(r6(c)), list(O).index(o)) for c, o in [(0.099, 50), (0.099, 100), (0.499, 50), (0.499, 100)]]

    def lab(v, l):
        if not l:
            return "no light"
        return f"{v / 1e6:.3g}M" if v >= 1e6 else (f"{v / 1e3:.3g}k" if v >= 1e3 else f"{v:.3g}")

    # 1. measured grid with numbers
    fig, ax = plt.subplots(figsize=(10, 7.5))
    data = np.where(lit, A, np.nan)
    psp.number_map(fig, ax, data, [[lab(A[i, j], lit[i, j]) for j in range(len(O))] for i in range(len(C))],
                   psp.SEQ, LogNorm(1e2, 3e6), "light per pulse (mV·µs, log scale)",
                   "Measured light per pulse (∫ photodiode dt), every setting", rows, cols,
                   "programmed ON time (µs)", "programmed current (mA)", nom)
    psp.save(fig, "1_integral_measured", "Median over OFF ≥ 10 ms; each value is the mean of 16-50 pulses (k = ×1000, M = ×1,000,000). "
             "Includes the turn-off flash. Black outline = nominal settings.\nUnits are relative (photodiode resistor not "
             "recorded). Numbers: TABLE_integral_mVus_by_current_and_on_time.csv")

    # 2. smooth interpolated map with contours and the no-light edge
    on = np.logspace(np.log10(2), np.log10(1000), 300)
    cur = np.logspace(np.log10(model.C.min()), np.log10(1.0), 300)
    OO, CC = np.meshgrid(on, cur)
    Z = model(OO, CC)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    Zm = np.ma.masked_less_equal(Z, 0)
    pcm = ax.pcolormesh(OO, CC * 1e3, Zm, cmap=psp.SEQ, norm=LogNorm(1e2, 3e6), shading="auto")
    levels = [1e2, 1e3, 1e4, 1e5, 1e6]
    cs = ax.contour(OO, CC * 1e3, Z, levels=levels, colors=psp.INK, linewidths=0.8)
    ax.clabel(cs, fmt=lambda v: f"{v:.0e}".replace("e+0", "e"), fontsize=8)
    _, dd, de = model.params(cur)
    ax.plot(dd - de, cur * 1e3, color=psp.NOM, lw=1.8, label="edge: no light to the left (ON = delay − δ)")
    gi, gj = np.meshgrid(range(len(C)), range(len(O)), indexing="ij")
    ax.scatter(O[gj.ravel()], C[gi.ravel()] * 1e3, s=10, c=np.where(lit.ravel(), psp.INK, "white"),
               edgecolors=psp.INK, linewidths=0.6, zorder=5, label="measured settings (hollow = no light)")
    ax.set(xscale="log", yscale="log", xlim=(2, 1000), ylim=(model.C.min() * 1e3 * 0.95, 1050),
           xlabel="ON time (µs)", ylabel="current (mA)",
           title="Light per pulse, interpolated between the measured settings")
    ax.grid(False)
    ax.legend(loc="lower right", fontsize=8)
    cb = fig.colorbar(pcm, ax=ax)
    cb.set_label("light per pulse (mV·µs, log scale)", color=psp.INK2)
    cb.outline.set_visible(False)
    psp.save(fig, "2_integral_interpolated_map",
             "Model: light = L(I) × (ON − delay(I) + δ(I)), parameters fitted per current and interpolated. "
             "Contours every ×10. Valid 5.62 mA - 1 A, OFF ≥ 10 ms.")

    # 3. slices: measured points + model curves
    fig, ax = plt.subplots(figsize=(9, 6))
    show = [0.01, 0.0316, 0.099, 0.316, 1.0]
    for c, col in zip(show, psp.ordinal(len(show))):
        i = list(C).index(r6(c))
        ok = lit[i]
        ax.plot(O[ok], A[i, ok], "o", color=col, ms=6, mec="white", mew=1, label=f"{c * 1e3:g} mA measured")
        x = np.logspace(np.log10(2), 3, 400)
        y = model(x, c)
        ax.plot(x[y > 0], y[y > 0], "-", color=col, lw=1.5)
    ax.plot([], [], "-", color=psp.INK2, label="model (lines)")
    ax.set(xscale="log", yscale="log", ylim=(50, 4e6), xlabel="ON time (µs)", ylabel="light per pulse (mV·µs)",
           title="Light per pulse vs ON time: measured (dots) and model (lines)")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    psp.save(fig, "3_integral_slices", "Each curve starts where ON passes the delay at that current; below that, no light.")

    # 4. how good the interpolation is
    fig, ax = plt.subplots(figsize=(10, 7.5))
    labels = [[("—" if not lit[i, j] else ("edge" if not np.isfinite(err[i, j]) else f"{err[i, j]:+.1f}"))
               for j in range(len(O))] for i in range(len(C))]
    psp.number_map(fig, ax, np.clip(np.abs(err), 0.01, None), labels, psp.SEQ2, LogNorm(0.1, 100),
                   "|error| (%, log scale)", "Interpolation check: % error predicting each setting with its whole "
                   "current hidden", rows, cols, "programmed ON time (µs)", "programmed current (mA)", nom)
    psp.save(fig, "4_integral_interpolation_check",
             "Each row was hidden in turn and predicted from the other currents. Small inside the lit region; "
             "large only right at the edge (ON just above the delay), where tiny timing errors matter.\n"
             "'—' = no light. 'edge' = first/last row, or a setting the check can't score.")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", nargs="+", type=Path, help="per-run CSVs from led_pulse_sweep.py")
    ap.add_argument("--out", type=Path, default=OUT, help="folder for tables and figures (default plots/integral)")
    ap.add_argument("--on-us", type=float, help="ON time to predict (us)")
    ap.add_argument("--ma", type=float, help="current to predict (mA)")
    args = ap.parse_args()
    OUT = args.out
    C, O, A, N, lit, D, model, P = build(args.csv)
    if args.on_us is not None and args.ma is not None:
        L, d, de = model.params(args.ma / 1e3)
        y = model(args.on_us, args.ma / 1e3)
        if not np.isfinite(y):
            print(f"{args.ma:g} mA is outside the fitted range ({model.C.min() * 1e3:g}-{model.C.max() * 1e3:g} mA)")
            return
        print(f"ON {args.on_us:g} us, {args.ma:g} mA, OFF >= 10 ms:")
        print(f"  steady level L = {L:.4g} mV, delay d = {d:.3g} us, extra delta = {de:.2g} us")
        print(f"  light per pulse = {y:.4g} mV*us" + ("   (no light: ON is shorter than the delay)" if y == 0 else ""))
        if 0 < args.on_us < 3 * d:
            print("  note: ON < 3x delay, close to the no-light edge -> less certain (can be tens of %)")
        i = np.argmin(abs(np.log(C / (args.ma / 1e3))))
        j = np.argmin(abs(np.log(O / args.on_us)))
        print(f"  nearest measured: {C[i] * 1e3:g} mA, {O[j]:g} us -> "
              + (f"{A[i, j]:.4g} mV*us" if lit[i, j] else "no light"))
        return
    err = leave_out_errors(C, O, A, lit, D, P)
    OUT.mkdir(parents=True, exist_ok=True)
    write_tables(C, O, A, N, lit, P, err)
    figures(C, O, A, lit, D, model, err)
    inner = [err[i, j] for i in range(len(C)) for j in range(len(O))
             if np.isfinite(err[i, j]) and O[j] >= 3 * P[i, 1]]
    allv = err[np.isfinite(err)]
    print(f"interpolation check: median |error| {np.median(abs(allv)):.2f} % over {len(allv)} settings; "
          f"max {np.max(abs(np.array(inner))):.2f} % where ON >= 3x delay")


if __name__ == "__main__":
    main()
