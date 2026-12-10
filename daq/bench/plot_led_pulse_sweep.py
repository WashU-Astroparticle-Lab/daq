# -*- coding: utf-8 -*-
"""Plot LED pulse sweep results from one or more summary CSVs written by ``led_pulse_sweep``.

    python -m daq.bench.plot_led_pulse_sweep data/led_pulse_sweep/*.csv --out plots/

Figures:

1. ``delay_vs_current``   -- trigger-to-light delay against current, one colour per OFF time,
   with a power-law fit to the long-OFF points.
2. ``lit_vs_on_time``     -- how long the light actually lasts against the programmed ON time.
3. ``plateau_vs_current`` -- light level once on, with a proportional reference.
4. ``spike_vs_on_time``   -- highest point above the plateau: the turn-off spike, except near 1 A
   where it is the turn-on overshoot. Settings with < 10 us of light are left out (no plateau).
5. ``nominal_over_time``  -- the interleaved nominal checks across every run given.

A setting counts as "lit" only if its plateau exceeds ``LIT_THRESHOLD_V``: with no light the
pulse-finder still reports a sub-millivolt "plateau" of noise, which must not be plotted as data.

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
        fig.savefig(args.out / f"{name}.png", dpi=130)
        plt.close(fig)
        print(f"wrote {args.out / name}.png")

    # 1. delay vs current
    fig, ax = plt.subplots(figsize=(7, 5))
    for off in offs:
        pts = sorted((r["current_a"], r["delay_s_mean"]) for r in lit if r["off_s"] == off)
        cur = np.array([p[0] for p in pts]); dl = np.array([p[1] for p in pts])
        ax.scatter(cur * 1e3, dl * 1e6, s=14, color=cmap(onorm(off)), label=f"OFF {off * 1e3:g} ms", alpha=0.8)
    rest = [(r["current_a"], r["delay_s_mean"]) for r in lit if r["off_s"] >= REST_OFF_S]
    if rest:
        cur = np.array([p[0] for p in rest]); dl = np.array([p[1] for p in rest])
        slope, icpt = np.polyfit(np.log10(cur), np.log10(dl), 1)
        xs = np.logspace(np.log10(cur.min()), np.log10(cur.max()), 50)
        at100 = 10 ** (icpt + slope * np.log10(0.1))
        ax.plot(xs * 1e3, 10 ** (icpt + slope * np.log10(xs)) * 1e6, "k--", lw=1,
                label=f"fit (OFF ≥ {REST_OFF_S * 1e3:g} ms): delay ∝ I^{slope:.2f}, {at100 * 1e6:.1f} µs at 100 mA")
    ax.set(xscale="log", yscale="log", xlabel="LED current (mA)", ylabel="light delay after trigger (µs)",
           title="Turn-on delay vs current (all ON times)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)
    save(fig, "delay_vs_current")

    # 2. lit duration vs programmed ON time (rested OFF times, averaged)
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in currents:
        by_on: Dict[float, List[float]] = {}
        for r in grid:
            if r["current_a"] == c and r["off_s"] >= REST_OFF_S:
                by_on.setdefault(r["on_s"], []).append(r["width_s_mean"] if r["lit"] else 0.0)
        if not by_on:
            continue
        on = np.array(sorted(by_on)); w = np.array([np.mean(by_on[o]) for o in on])
        ax.plot(on * 1e6, np.where(w > 0, w, np.nan) * 1e6, "o-", ms=3, color=cmap(cnorm(c)), label=f"{c * 1e3:.3g} mA")
    xs = np.array([1, 1000])
    ax.plot(xs, xs, "k:", lw=1, label="light = programmed")
    ax.set(xscale="log", yscale="log", xlabel="programmed ON time (µs)", ylabel="light actually on (µs)",
           title=f"Actual light duration (OFF ≥ {REST_OFF_S * 1e3:g} ms); missing = no light")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)
    save(fig, "lit_vs_on_time")

    # 3. plateau vs current
    fig, ax = plt.subplots(figsize=(7, 5))
    pts = [(r["current_a"], r["plateau_v_mean"]) for r in lit if r["off_s"] >= REST_OFF_S and r["width_s_mean"] > 20e-6]
    cur = np.array([p[0] for p in pts]); pl = np.array([p[1] for p in pts])
    ax.scatter(cur * 1e3, pl * 1e3, s=14, color="C0", label="plateau (light on ≥ 20 µs)")
    if len(cur):
        k = float(np.median(pl / cur))
        xs = np.logspace(np.log10(cur.min()), np.log10(cur.max()), 20)
        ax.plot(xs * 1e3, k * xs * 1e3, "k--", lw=1, label=f"proportional: {k:.2f} mV per mA")
    ax.set(xscale="log", yscale="log", xlabel="LED current (mA)", ylabel="photodiode plateau (mV)",
           title="Light level vs current")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    save(fig, "plateau_vs_current")

    # 4. peak above plateau (turn-off spike; turn-on overshoot near 1 A)
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in currents:
        by_on: Dict[float, List[float]] = {}
        for r in lit:
            if r["current_a"] == c and r["off_s"] >= REST_OFF_S and r["width_s_mean"] >= 10e-6:
                by_on.setdefault(r["on_s"], []).append(r["spike_v_mean"])
        if by_on:
            on = np.array(sorted(by_on))
            ax.plot(on * 1e6, [np.mean(by_on[o]) * 1e3 for o in on], "o-", ms=3, color=cmap(cnorm(c)), label=f"{c * 1e3:.3g} mA")
    ax.set(xscale="log", xlabel="programmed ON time (µs)", ylabel="peak above plateau (mV)",
           title="Peak above plateau (turn-off spike; turn-on overshoot near 1 A)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)
    save(fig, "spike_vs_on_time")

    # 5. nominal checks over time
    nom = [r for r in rows if r["kind"] == "nominal"]
    if nom:
        t0 = min(r["time"] for r in nom)
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for key in sorted({(r["on_s"], r["current_a"]) for r in nom}):
            sel = sorted((r for r in nom if (r["on_s"], r["current_a"]) == key), key=lambda r: r["time"])
            mins = [(r["time"] - t0).total_seconds() / 60 for r in sel]
            pl = np.array([r["plateau_v_mean"] for r in sel])
            label = f"{key[0] * 1e6:g} µs, {key[1] * 1e3:g} mA"
            axes[0].plot(mins, (pl / pl[0] - 1) * 100, "o-", ms=3, label=label)
            axes[1].plot(mins, [r["delay_s_mean"] * 1e6 for r in sel], "o-", ms=3, label=label)
        axes[0].set(ylabel="plateau change from first check (%)", title="Nominal checks over the session")
        axes[1].set(ylabel="light delay (µs)", xlabel="minutes since first check", yscale="log")
        for a in axes:
            a.grid(alpha=0.3); a.legend(fontsize=7)
        save(fig, "nominal_over_time")


if __name__ == "__main__":
    main()
