# -*- coding: utf-8 -*-
"""Plot LED pulse sweep results from one or more summary CSVs written by ``led_pulse_sweep``.

    python -m daq.bench.plot_led_pulse_sweep data/led_pulse_sweep/*.csv --out plots/

Figures:

1. ``delay_vs_current``   -- trigger-to-light delay against current, one colour per OFF time,
   with a power-law fit to the long-OFF points.
2. ``lit_vs_on_time``     -- how long the light actually lasts against the programmed ON time.
3. ``plateau_vs_current`` -- light level once on, with a proportional reference.
4. ``nominal_over_time``  -- the interleaved nominal checks across every run given.

Points that would mislead are left out or marked:

* "lit" only if the plateau exceeds ``LIT_THRESHOLD_V``: with no light the pulse-finder still
  reports a sub-millivolt "plateau" of noise.
* "flash only" when the pulse ended before the light reached half its level (delay >= ON): the
  only light is the turn-off flash, so its "delay" and "duration" are not the LED's.
* plateau only where the light was on for at least 5 rise times (it had settled).

Turn-off spike and turn-on overshoot need the raw waveforms to separate, so they are not plotted
here (see ``pulse_shape_plots.py`` in the results folder).

"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

LIT_THRESHOLD_V = 2e-3
REST_OFF_S = 30e-3
"""OFF times at or above this are treated as fully rested (the delay stops changing)."""


def load(paths: Sequence[Path]) -> List[Dict[str, float]]:
    """Read summary CSVs into a list of dicts with numeric fields, tagging each with its run."""
    rows = []
    for run, path in enumerate(paths):
        for r in csv.DictReader(open(path, newline="")):
            if r.get("error"):
                continue
            row: Dict[str, float] = {"run": run, "kind": r["kind"], "time": dt.datetime.fromisoformat(r["time_utc"])}
            for k, v in r.items():
                if k in ("kind", "time_utc", "error"):
                    continue
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = np.nan
            # grid values from different runs differ in the last bits (5e-06 vs 4.999...e-06);
            # round them so equal settings group together
            for k in ("on_s", "off_s", "current_a"):
                row[k] = float(f"{row[k]:.6g}")
            row["lit"] = row.get("plateau_v_mean", np.nan) > LIT_THRESHOLD_V
            rows.append(row)
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("plots"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.csv)
    grid = [r for r in rows if r["kind"] == "grid"]
    lit = [r for r in grid if r["lit"]]
    currents = sorted({r["current_a"] for r in grid})
    offs = sorted({r["off_s"] for r in grid})
    cnorm = LogNorm(min(currents), max(currents))
    onorm = LogNorm(min(offs), max(offs))
    cmap = plt.get_cmap("viridis")

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(args.out / f"{name}.png", dpi=200)
        fig.savefig(args.out / f"{name}.pdf")    # vector copy: zoom without blur
        plt.close(fig)
        print(f"wrote {args.out / name}.png")

    def flash(r) -> bool:
        return r["delay_s_mean"] >= r["on_s"]

    # 1. delay vs current (flash-only pulses left out: their "delay" is just the ON time)
    fig, ax = plt.subplots(figsize=(7, 5))
    real = [r for r in lit if not flash(r)]
    for off in offs:
        pts = sorted((r["current_a"], r["delay_s_mean"]) for r in real if r["off_s"] == off)
        cur = np.array([p[0] for p in pts]); dl = np.array([p[1] for p in pts])
        ax.scatter(cur * 1e3, dl * 1e6, s=14, color=cmap(onorm(off)), label=f"OFF {off * 1e3:g} ms", alpha=0.8)
    rest = [(r["current_a"], r["delay_s_mean"]) for r in real if r["off_s"] >= REST_OFF_S]
    if rest:
        cur = np.array([p[0] for p in rest]); dl = np.array([p[1] for p in rest])
        slope, icpt = np.polyfit(np.log10(cur), np.log10(dl), 1)
        xs = np.logspace(np.log10(cur.min()), np.log10(cur.max()), 50)
        at100 = 10 ** (icpt + slope * np.log10(0.1))
        ax.plot(xs * 1e3, 10 ** (icpt + slope * np.log10(xs)) * 1e6, "k--", lw=1,
                label=f"fit (OFF ≥ {REST_OFF_S * 1e3:g} ms): delay ∝ I^{slope:.2f}, {at100 * 1e6:.1f} µs at 100 mA")
    ax.set(xscale="log", yscale="log", xlabel="LED current (mA)", ylabel="light delay after TTL edge (µs)",
           title="Turn-on delay vs current (every ON time that produced real light)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)
    fig.text(0.01, 0.005, "Delay = TTL rising edge → light at 50 % of its level. Pulses that ended before the light "
             "started are left out.", fontsize=7, color="0.4")
    save(fig, "delay_vs_current")

    # 2. lit duration vs programmed ON time (rested OFF times, averaged)
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in currents:
        by_on: Dict[float, List[Dict[str, float]]] = {}
        for r in grid:
            if r["current_a"] == c and r["off_s"] >= REST_OFF_S:
                by_on.setdefault(r["on_s"], []).append(r)
        if not by_on:
            continue
        on = np.array(sorted(by_on))
        w = np.array([np.mean([r["width_s_mean"] if r["lit"] else 0.0 for r in by_on[o]]) for o in on])
        fl = np.array([np.mean([r["lit"] and flash(r) for r in by_on[o]]) > 0.5 for o in on])
        ok = (w > 0) & ~fl
        col = cmap(cnorm(c))
        ax.plot(on[ok] * 1e6, w[ok] * 1e6, "o-", ms=3, color=col, label=f"{c * 1e3:g} mA")
        if fl.any():
            ax.plot(on[fl] * 1e6, w[fl] * 1e6, "o", ms=5, mfc="none", mec=col)
    ax.plot([], [], "o", ms=5, mfc="none", mec="0.4", label="flash only (pulse ended\nbefore the light started)")
    xs = np.array([1, 1000])
    ax.plot(xs, xs, "k:", lw=1, label="light = programmed")
    ax.set(xscale="log", yscale="log", xlabel="programmed ON time (µs)", ylabel="light actually on (µs)",
           title=f"Actual light duration (OFF ≥ {REST_OFF_S * 1e3:g} ms); missing = no light")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)
    save(fig, "lit_vs_on_time")

    # 3. plateau vs current, only where the light had time to settle
    fig, ax = plt.subplots(figsize=(7, 5))
    pts = [(r["current_a"], r["plateau_v_mean"]) for r in lit if r["off_s"] >= REST_OFF_S and not flash(r)
           and r["width_s_mean"] >= max(20e-6, 5 * r["rise_s_mean"])]
    cur = np.array([p[0] for p in pts]); pl = np.array([p[1] for p in pts])
    ax.scatter(cur * 1e3, pl * 1e3, s=14, color="C0", label="plateau (light on ≥ 5 rise times)")
    if len(cur):
        k = float(np.median(pl / cur))
        xs = np.logspace(np.log10(cur.min()), np.log10(cur.max()), 20)
        ax.plot(xs * 1e3, k * xs * 1e3, "k--", lw=1, label=f"proportional: {k:.2f} mV per mA")
    ax.set(xscale="log", yscale="log", xlabel="LED current (mA)", ylabel="photodiode plateau (mV)",
           title="Light level vs current")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    save(fig, "plateau_vs_current")

    # 4. nominal checks over time: one line segment per run (no lines across the gaps between runs)
    nom = [r for r in rows if r["kind"] == "nominal"]
    if nom:
        t0 = min(r["time"] for r in nom)
        mins = lambda r: (r["time"] - t0).total_seconds() / 60
        keys = sorted({(r["on_s"], r["current_a"]) for r in nom})
        colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
        fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        for col, key in zip(colors, keys):
            sel = sorted((r for r in nom if (r["on_s"], r["current_a"]) == key), key=lambda r: r["time"])
            p0, d0 = sel[0]["plateau_v_mean"], sel[0]["delay_s_mean"]
            for run in sorted({r["run"] for r in sel}):
                rs = [r for r in sel if r["run"] == run]
                x = [mins(r) for r in rs]
                axes[0].plot(x, [(r["plateau_v_mean"] / p0 - 1) * 100 for r in rs], "o-", ms=3, color=col,
                             label=f"{key[0] * 1e6:g} µs, {key[1] * 1e3:g} mA" if run == sel[0]["run"] else None)
                axes[1].plot(x, [(r["delay_s_mean"] - d0) * 1e6 for r in rs], "o-", ms=3, color=col)
        for run in sorted({r["run"] for r in nom}):
            x0 = min(mins(r) for r in nom if r["run"] == run)
            for a in axes:
                a.axvline(x0, color="0.6", lw=0.8)
            axes[0].text(x0, 1.02, f" run {int(run) + 1}", transform=axes[0].get_xaxis_transform(), fontsize=8, color="0.3")
        axes[0].set(ylabel="light level change\nfrom first check (%)")
        axes[1].set(ylabel="delay change from\nfirst check (µs)", xlabel="minutes since first check")
        axes[0].set_title("Nominal checks over the session", pad=16)
        axes[0].legend(fontsize=7, ncol=2)
        for a in axes:
            a.grid(alpha=0.3)
        fig.text(0.01, 0.005, "Grey lines = start of each run, where the scope re-picks its vertical scale; the small "
                 "steps in light level line up with them. No data between runs.", fontsize=7, color="0.4")
        save(fig, "nominal_over_time")

if __name__ == "__main__":
    main()
