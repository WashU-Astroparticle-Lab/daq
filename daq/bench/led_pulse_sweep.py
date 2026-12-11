# -*- coding: utf-8 -*-
"""Sweep DC2200 LED pulses (ON time, OFF time, current) and record the photodiode on a scope.

Bench setup this is written for:

- Thorlabs DC2200 on its 2 A terminal (LED2), current limit 1.000 A, so pulse brightness in
  percent is ``current_mA / 10``.
- The DC2200's rear SMA MOD IN/OUT (a TTL copy of the pulse train in pulse mode) on scope
  channel 2, which is also the trigger source.
- The photodiode load resistor on scope channel 1.

Run from the command line::

    python -m daq.bench.led_pulse_sweep --condition "bench, M625F2, 1 kOhm load"
    python -m daq.bench.led_pulse_sweep --condition "bench, repeat after warm-up" --nominal-only --repeats 20
    python -m daq.bench.led_pulse_sweep --condition "bench, nominal 10k" --nominal-only --pulses 10000 --warmup-min 20
    python -m daq.bench.led_pulse_sweep --condition "bench, top-up" --pulses 100 --off-ms 100 --have run1.csv run2.csv

``--pulses N`` captures N pulses per setting in chunks of up to 500 (the scope's segment limit).
With ``--nominal-only`` the four nominal cases take turns chunk by chunk, so slow drift affects
all four alike, and the photodiode volts/division is locked per current (autoranged once, then
kept), because a change of volts/division alone moved the nominal plateau by up to ~1 % on
2026-12-08. In a grid each setting is still autoranged (``--scale-mv`` fixes it by hand).
``--have`` lists earlier run CSVs; each grid setting then gets only the pulses it is missing.

Every setting is written to one HDF5 file as soon as it is measured (raw 8-bit codes plus
the scope's scaling preamble, so nothing is lost to rounding), alongside a CSV with one
summary row per setting. An interrupted run keeps everything measured up to that point.

"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..config import get_data_folder
from ..instruments import DC2200, DSOX1204A, InstrumentError

__all__ = [
    "CURRENTS_A",
    "LEDPulseSweep",
    "NOMINAL_CASES",
    "OFF_TIMES_S",
    "ON_TIMES_S",
    "pulse_metrics",
]

ON_TIMES_S: Tuple[float, ...] = (2e-6, 5e-6, 10e-6, 20e-6, 50e-6, 100e-6, 200e-6, 500e-6, 1e-3)
OFF_TIMES_S: Tuple[float, ...] = (1e-3, 2e-3, 5e-3, 10e-3, 20e-3, 30e-3, 50e-3, 100e-3, 200e-3, 500e-3)
# 0.1 % to 100 % of 1 A, log spaced (4 points per decade, 3 significant figures, as run on
# 2026-12-08), plus the two nominal currents.
CURRENTS_A: Tuple[float, ...] = tuple(
    sorted({float(f"{c:.3g}") for c in np.logspace(-3, 0, 13)} | {0.099, 0.499})
)
NOMINAL_CASES: Tuple[Tuple[float, float, float], ...] = (
    (50e-6, 30e-3, 0.099),
    (50e-6, 30e-3, 0.499),
    (100e-6, 30e-3, 0.099),
    (100e-6, 30e-3, 0.499),
)
"""(ON time s, OFF time s, current A) for the four nominal operating points."""

TTL_CHANNEL = 2
PD_CHANNEL = 1
TTL_SCALE_V = 1.0
TTL_OFFSET_V = 2.5
SCALE_RANGE_V = (1e-3, 5.0)
"""Vertical scale limits for the photodiode channel, volts per division."""
BASELINE_DIVS = 3.0
"""Divisions below screen centre at which the pre-pulse baseline is placed."""
TARGET_PEAK_DIVS = 6.0
"""Divisions above the baseline the autoranged pulse peak should reach (screen top is 7)."""


# ---------------------------------------------------------------------------- analysis
def pulse_metrics(t: np.ndarray, v: np.ndarray, on_time_s: float) -> Dict[str, np.ndarray]:
    """Per-segment pulse figures from photodiode records triggered on the DC2200 TTL edge.

    Light does not start at the trigger: on the bench the LED lit ~33 us after the TTL edge at
    99 mA and ~8 us after at 499 mA, and a short spike follows turn-off. So every figure is
    taken relative to where the light actually is -- the stretch above half the plateau --
    rather than the programmed ON window.

    :param t: Sample times in seconds, TTL rising edge at 0, shape ``(points,)``.
    :param v: Records in volts, shape ``(segments, points)``.
    :param on_time_s: Programmed ON time (kept for the record; the light window is measured).
    :returns: Arrays of length ``segments``, NaN where no light was seen:
        ``baseline_v`` (mean before the trigger); ``plateau_v`` (median above baseline while
        lit); ``peak_v`` (maximum above baseline); ``spike_v`` (peak minus plateau, the
        turn-off overshoot); ``delay_s`` (trigger to light at 50 % of plateau); ``width_s``
        (time the light stays above 50 %); ``rise_s`` / ``fall_s`` (10-90 % of plateau);
        ``area_vs`` (integral above baseline after the trigger); ``plateau_mid_v`` (mean of the
        middle 60 % of the lit window: away from both edges and the turn-off spike, and not
        stepped by the 8-bit codes the way the median is).

    """
    v = np.atleast_2d(v)
    n = len(v)
    pre = t < 0
    baseline = v[:, pre].mean(axis=1) if pre.any() else np.zeros(n)
    s = v - baseline[:, None]
    after = t >= 0
    trapezoid = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz
    out = {k: np.full(n, np.nan) for k in
           ("plateau_v", "plateau_mid_v", "peak_v", "spike_v", "delay_s", "width_s", "rise_s", "fall_s")}
    out["baseline_v"] = baseline
    out["area_vs"] = trapezoid(s[:, after], t[after], axis=1)
    noise = s[:, pre].std(axis=1) if pre.sum() > 2 else np.zeros(n)
    ta = t[after]
    for i, row in enumerate(s[:, after]):
        peak = row.max()
        out["peak_v"][i] = peak
        if peak <= max(5 * noise[i], 0):
            continue                                   # no light distinguishable from noise
        lit = row > 0.5 * np.percentile(row, 99)
        plateau = float(np.median(row[lit]))
        if plateau <= 0:
            continue
        out["plateau_v"][i] = plateau
        out["spike_v"][i] = peak - plateau
        above = np.flatnonzero(row >= 0.5 * plateau)
        on_i, off_i = above[0], above[-1]
        out["delay_s"][i] = ta[on_i]
        out["width_s"][i] = ta[off_i] - ta[on_i]
        trim = int(0.2 * (off_i - on_i))
        if off_i - on_i - 2 * trim >= 3:
            out["plateau_mid_v"][i] = float(row[on_i + trim:off_i - trim + 1].mean())

        def first(mask: np.ndarray, start: int) -> float:
            idx = np.flatnonzero(mask[start:])
            return ta[start + idx[0]] if idx.size else np.nan

        r10 = first(row >= 0.1 * plateau, 0)
        r90 = first(row >= 0.9 * plateau, 0)
        out["rise_s"][i] = r90 - r10
        last90 = np.flatnonzero(row >= 0.9 * plateau)[-1]
        out["fall_s"][i] = first(row <= 0.1 * plateau, last90) - ta[last90]
    return out


def ttl_timing(t: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    """Width of the first high stretch of the TTL record and its start time.

    :param t: Sample times in seconds.
    :param v: TTL record in volts.
    :returns: ``(width_s, start_s)``; NaN where the edge is outside the record.

    """
    high = v > 0.5 * (np.nanmax(v) + np.nanmin(v))
    up = np.flatnonzero(~high[:-1] & high[1:])
    start = t[up[0] + 1] if up.size else (t[0] if high[0] else np.nan)
    down = np.flatnonzero(high[:-1] & ~high[1:] & (t[1:] > (start if np.isfinite(start) else t[0])))
    width = t[down[0] + 1] - start if down.size and np.isfinite(start) else np.nan
    return width, start


# ---------------------------------------------------------------------------- sweep
class LEDPulseSweep:
    """Step a DC2200 through pulse settings and record each on a DSOX1204A.

    :param led: Open :class:`~daq.instruments.DC2200`.
    :param scope: Open :class:`~daq.instruments.DSOX1204A`.
    :param out_dir: Folder for the HDF5 and CSV files.
    :param condition: Free-text label for the test conditions (setup, location, anything that
        differs between runs), stored with the data and used in the file name.
    :param note: Free-text note stored with the run.
    :param on_times_s: Pulse ON times to sweep.
    :param off_times_s: Pulse OFF times to sweep.
    :param currents_a: Pulse currents to sweep.
    :param capture_s: Target capture time per setting; the segment count is this divided by
        the pulse period, clipped to ``[min_segments, max_segments]``.
    :param min_segments: Fewest pulses captured per setting.
    :param max_segments: Most pulses captured per setting (instrument limit 500).
    :param points: Points per record (100, 250, 500 or 1000).
    :param nominal_every: Re-measure the nominal cases and a dark record after this many
        grid settings; ``0`` disables the interleaving.
    :param expected_limit_a: Current limit the DC2200 must read back; the run aborts otherwise,
        because the limit defines what every brightness percentage means.
    :param terminal: DC2200 output terminal the LED is on.
    :param lock_scale: Autorange the photodiode channel once per current, then keep that
        volts/division for every later setting at the same current.
    :param fixed_scales_v: Volts/division to use for given currents (A -> V/div); implies locking.

    """

    def __init__(
        self,
        led: DC2200,
        scope: DSOX1204A,
        *,
        out_dir: Optional[Path] = None,
        condition: str = "unspecified",
        note: str = "",
        on_times_s: Sequence[float] = ON_TIMES_S,
        off_times_s: Sequence[float] = OFF_TIMES_S,
        currents_a: Sequence[float] = CURRENTS_A,
        capture_s: float = 1.0,
        min_segments: int = 16,
        max_segments: int = 50,
        points: int = 1000,
        nominal_every: int = 25,
        expected_limit_a: float = 1.0,
        terminal: int = 2,
        lock_scale: bool = False,
        fixed_scales_v: Optional[Dict[float, float]] = None,
    ) -> None:
        self.led, self.scope = led, scope
        self.out_dir = Path(out_dir) if out_dir else Path(get_data_folder()) / "led_pulse_sweep"
        self.condition, self.note = condition, note
        self.on_times_s, self.off_times_s, self.currents_a = list(on_times_s), list(off_times_s), list(currents_a)
        self.capture_s, self.min_segments, self.max_segments = capture_s, min_segments, max_segments
        self.points, self.nominal_every = points, nominal_every
        self.expected_limit_a, self.terminal = expected_limit_a, terminal
        self._scale_guess: Dict[float, float] = {}
        self.fixed_scales_v = {round(k, 6): v for k, v in (fixed_scales_v or {}).items()}
        self.lock_scale = lock_scale or bool(self.fixed_scales_v)
        self._locked: Dict[float, Tuple[float, float]] = {}     # current -> (V/div, baseline V)

    # ------------------------------------------------------------------ plan
    def grid(self) -> List[Tuple[float, float, float]]:
        """Return the full (ON, OFF, current) grid in measurement order."""
        return [(on, off, cur) for off in self.off_times_s for on in self.on_times_s for cur in self.currents_a]

    def plan(self, *, nominal_only: bool = False, repeats: int = 1, pulses: Optional[int] = None,
             have: Optional[Dict[Tuple[float, float, float], int]] = None) -> List[Dict[str, Any]]:
        """Return the ordered list of measurements, with nominal/dark checks interleaved.

        :param nominal_only: Measure only the nominal cases (plus a dark record), *repeats*
            times -- for watching drift over time.
        :param repeats: Number of nominal blocks when *nominal_only*.
        :param pulses: Capture this many pulses per setting, in chunks of ``max_segments``.
            With *nominal_only* the four cases take turns chunk by chunk (dark record at the
            start and end); otherwise each grid setting gets its chunks back to back.
        :param have: Pulses already recorded per grid setting (see :func:`pulses_on_record`);
            with *pulses*, each grid setting gets only the pulses still missing (a top-up).
        :returns: One dict per measurement with ``kind``, ``on_s``, ``off_s``, ``current_a``
            (and ``chunk``, ``want_segments`` when *pulses* is given).

        """
        if pulses:
            def split(n: int) -> List[int]:
                return [min(self.max_segments, n - k) for k in range(0, n, self.max_segments)]

            chunks = split(pulses)
            dark = dict(kind="dark", on_s=NOMINAL_CASES[0][0], off_s=NOMINAL_CASES[0][1], current_a=0.0,
                        chunk=0, want_segments=self.min_segments)
            if nominal_only:
                body = [dict(kind="nominal", on_s=on, off_s=off, current_a=cur, chunk=k, want_segments=n)
                        for k, n in enumerate(chunks) for on, off, cur in NOMINAL_CASES]
            else:
                have = have or {}
                body = []
                for on, off, cur in self.grid():
                    missing = pulses - have.get(_key(on, off, cur), 0)
                    for k, n in enumerate(split(missing) if missing > 0 else []):
                        n = max(n, 2)                       # the scope's smallest segmented capture
                        body.append(dict(kind="grid", on_s=on, off_s=off, current_a=cur, chunk=k, want_segments=n))
            return [dark] + body + [dict(dark)]

        def block() -> List[Dict[str, Any]]:
            items = [dict(kind="nominal", on_s=on, off_s=off, current_a=cur) for on, off, cur in NOMINAL_CASES]
            return items + [dict(kind="dark", on_s=NOMINAL_CASES[0][0], off_s=NOMINAL_CASES[0][1], current_a=0.0)]

        if nominal_only:
            return [item for _ in range(repeats) for item in block()]
        out = block()
        for i, (on, off, cur) in enumerate(self.grid(), 1):
            out.append(dict(kind="grid", on_s=on, off_s=off, current_a=cur))
            if self.nominal_every and i % self.nominal_every == 0:
                out += block()
        return out + block()

    def segments_for(self, period_s: float) -> int:
        """Number of pulses to capture for a pulse period."""
        return int(np.clip(round(self.capture_s / period_s), self.min_segments, self.max_segments))

    def estimate_s(self, plan: Sequence[Dict[str, Any]]) -> float:
        """Wall-clock estimate: settle + capture + ~33 ms per transferred segment + ~1.5 s setup.

        Fitted to the 2026-12-08 runs (predicted 37/26/32/29 min, took 38/26/32/29 min).
        """
        total = 0.0
        for item in plan:
            period = item["on_s"] + item["off_s"]
            n = item.get("want_segments") or self.segments_for(period)
            total += min(3.0, max(0.05, 5 * period)) + n * period + 0.033 * n + 1.46
        return total

    # ------------------------------------------------------------------ hardware steps
    def check_setup(self) -> Dict[str, Any]:
        """Verify the bench matches what the sweep assumes, before anything is driven."""
        limit = self.led.current_limit
        if abs(limit - self.expected_limit_a) > 1e-6:
            raise InstrumentError(
                f"DC2200 current limit reads {limit} A, expected {self.expected_limit_a} A; "
                "brightness percentages would mean different currents. Set the limit on the front panel."
            )
        if self.led.terminal != self.terminal:
            raise InstrumentError(f"DC2200 terminal is {self.led.terminal}, expected {self.terminal}")
        if not self.scope.has_segmented_memory():
            raise InstrumentError("The scope reports no SGM license; segmented capture is unavailable.")
        self.led.output = False
        s = self.scope
        s.configure_channel(PD_CHANNEL, scale_v=0.2, offset_v=0.2 * BASELINE_DIVS)
        s.configure_channel(TTL_CHANNEL, scale_v=TTL_SCALE_V, offset_v=TTL_OFFSET_V)
        for ch in (3, 4):
            s.configure_channel(ch, scale_v=1.0, display=False)
        s.configure_edge_trigger(source=f"CHANnel{TTL_CHANNEL}", level_v=1.5, sweep="NORMal")
        s.prepare_transfer(points=self.points)
        return dict(led_idn=self.led.idn, scope_idn=self.scope.idn, led_limit_a=limit,
                    led_head=self.led.query(f"SYSTEM:TERMINAL{self.terminal}:HTYPE?"))

    def _set_pd_scale(self, scale_v: float, baseline_v: float) -> float:
        scale_v = float(np.clip(scale_v, *SCALE_RANGE_V))
        self.scope.configure_channel(PD_CHANNEL, scale_v=scale_v, offset_v=baseline_v + BASELINE_DIVS * scale_v)
        return self.scope.channel_scale(PD_CHANNEL)

    def autorange(self, current_a: float, on_s: float, period_s: float) -> float:
        """Choose the photodiode channel's volts/division so the pulse fills ~6 divisions.

        Single real-time records are taken and the scale is widened on clipping or narrowed
        when the pulse uses under 3 divisions, up to eight tries.

        :returns: The volts/division finally set.

        """
        s = self.scope
        key = round(current_a, 6)
        if self.lock_scale and key in self._locked:
            scale, baseline = self._locked[key]
            return self._set_pd_scale(scale, baseline)
        if key in self.fixed_scales_v:
            scale = self._set_pd_scale(self.fixed_scales_v[key], 0.0)
            s.configure_acquisition()
            s.digitize(timeout_s=3 * period_s + 2)
            wf = s.read_waveform(PD_CHANNEL)
            t = wf.times()
            baseline = float(wf.volts()[t < 0].mean()) if (t < 0).any() else 0.0
            scale = self._set_pd_scale(scale, baseline)
            self._locked[key] = (scale, baseline)
            print(f"  scale locked at {scale * 1e3:g} mV/div for {current_a * 1e3:g} mA (fixed)")
            return scale
        scale = self._scale_guess.get(current_a, 0.2)
        baseline = 0.0
        scale = self._set_pd_scale(scale, baseline)
        s.configure_acquisition()
        for _ in range(8):
            s.digitize(timeout_s=3 * period_s + 2)
            wf = s.read_waveform(PD_CHANNEL)
            t, v = wf.times(), wf.volts()
            baseline = float(v[t < 0].mean()) if (t < 0).any() else 0.0
            peak = float(v[t >= 0].max() - baseline)
            if wf.clipped_fraction() > 0.001:
                if scale >= SCALE_RANGE_V[1]:
                    break
                scale = self._set_pd_scale(scale * 4, baseline)
                continue
            if peak < 3 * scale and scale > SCALE_RANGE_V[0]:
                scale = self._set_pd_scale(max(peak, 0.0) / TARGET_PEAK_DIVS, baseline)
                continue
            break
        self._scale_guess[current_a] = scale
        if self.lock_scale:
            self._locked[key] = (scale, baseline)
            print(f"  scale locked at {scale * 1e3:g} mV/div for {current_a * 1e3:g} mA (autoranged once)")
        return scale

    def measure(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Configure, capture and analyse one setting.

        :returns: Dict with ``codes`` (segments x points), ``ttl_codes``, ``preambles``,
            ``tags``, ``readback`` and summary ``stats``.

        """
        led, s = self.led, self.scope
        on, off, cur = item["on_s"], item["off_s"], item["current_a"]
        period = on + off
        dark = cur <= 0
        led.output = False
        readback: Dict[str, Any] = {}
        if not dark:
            led.configure_pulse(on, off_time_s=off, brightness_pct=cur / led.current_limit * 100.0, count=0)
            readback = led.settings()
        # Light can lag the trigger by tens of us at low current, so leave ~100 us extra.
        window = 1.3 * on + 100e-6
        s.configure_timebase(scale_s=window / 9.0)          # LEFT reference: 1 div pre-trigger
        n = item.get("want_segments") or self.segments_for(period)
        if dark:
            # No pulses means no trigger: free-run so the record shows the bare baseline/pickup.
            scale = self._set_pd_scale(self._scale_guess.get(min(self.currents_a), 0.002), 0.0)
        else:
            s.trigger_sweep = "NORMal"
            led.output = True
            time.sleep(min(3.0, max(0.05, 5 * period)))
            scale = self.autorange(cur, on, period)
            measured = led.measured_current
            readback["measured_current_a"] = measured if abs(measured) < 1e30 else float("nan")  # 9.9e37 = no reading
        if dark:
            # With the LED off there is no TTL edge, and segmented capture always waits for real
            # triggers, so trigger on the AC line: 60 Hz, always present, uncorrelated with the LED.
            s.configure_edge_trigger(source="LINE", sweep="NORMal")
            s.configure_acquisition(segments=self.min_segments)
            try:
                took = s.digitize(timeout_s=self.min_segments / 50 + 5)
                count = s.segment_count()
                codes, tags, first = s.read_segments(PD_CHANNEL, range(1, count + 1))
                ttl_codes, _, ttl_first = s.read_segments(TTL_CHANNEL, [1])
            finally:
                s.configure_edge_trigger(source=f"CHANnel{TTL_CHANNEL}", level_v=1.5, sweep="NORMal")
        else:
            s.configure_acquisition(segments=max(n, 2))
            took = s.digitize(timeout_s=n * period * 2 + 5)
            led.output = False
            count = s.segment_count()
            codes, tags, first = s.read_segments(PD_CHANNEL, range(1, count + 1))
            ttl_codes, _, ttl_first = s.read_segments(TTL_CHANNEL, [1])
        t = first.times()
        volts = (codes.astype(float) - first.y_reference) * first.y_increment + first.y_origin
        m = pulse_metrics(t, volts, on)
        if dark:   # no light: keep baseline/peak/area (pickup), blank the light-shape figures
            for key in ("plateau_v", "plateau_mid_v", "spike_v", "delay_s", "width_s", "rise_s", "fall_s"):
                m[key] = np.full_like(m[key], np.nan)
        ttl_v = (ttl_codes[0].astype(float) - ttl_first.y_reference) * ttl_first.y_increment + ttl_first.y_origin
        ttl_width, ttl_start = ttl_timing(t, ttl_v)
        clipped = float(np.mean((codes <= 0) | (codes >= 255)))
        stats: Dict[str, Any] = dict(
            segments=int(count), capture_s=round(took, 3), pd_scale_v=scale, clipped_fraction=clipped,
            ttl_width_s=ttl_width, ttl_start_s=ttl_start,
            tag_step_s=float(np.median(np.diff(tags))) if len(tags) > 1 else np.nan,
        )
        for key, arr in m.items():
            stats[f"{key}_mean"] = float(np.nanmean(arr)) if np.isfinite(arr).any() else np.nan
            stats[f"{key}_std"] = float(np.nanstd(arr)) if np.isfinite(arr).any() else np.nan
        return dict(codes=codes, tags=tags, preamble=first.preamble, ttl_codes=ttl_codes,
                    ttl_preamble=ttl_first.preamble, readback=readback, stats=stats)

    def warm_up(self, minutes: float) -> None:
        """Pulse the LED through the nominal cases (30 s each, in turn) for *minutes*, no capture.

        On 2026-12-08 the delay shortened by 0.2-0.4 us over the first ~20 min and then stayed flat.
        """
        if minutes <= 0:
            return
        end = time.monotonic() + minutes * 60
        print(f"Warming up {minutes:g} min on the nominal cases ...")
        try:
            while time.monotonic() < end:
                for on, off, cur in NOMINAL_CASES:
                    self.led.output = False
                    self.led.configure_pulse(on, off_time_s=off, brightness_pct=cur / self.led.current_limit * 100.0,
                                             count=0)
                    self.led.output = True
                    time.sleep(max(0.0, min(30.0, end - time.monotonic())))
                    if time.monotonic() >= end:
                        break
                print(f"  {max(0.0, (end - time.monotonic()) / 60):.1f} min left")
        finally:
            self.led.output = False

    # ------------------------------------------------------------------ run
    def run(self, *, nominal_only: bool = False, repeats: int = 1, pulses: Optional[int] = None,
            warmup_min: float = 0.0, have: Optional[Dict[Tuple[float, float, float], int]] = None) -> Path:
        """Measure the whole plan, saving after every setting.

        :param nominal_only: See :meth:`plan`.
        :param repeats: See :meth:`plan`.
        :param pulses: See :meth:`plan`.
        :param have: See :meth:`plan`.
        :param warmup_min: Minutes of pulsing (no capture) before the first measurement.
        :returns: Path of the HDF5 file.

        """
        import h5py

        plan = self.plan(nominal_only=nominal_only, repeats=repeats, pulses=pulses, have=have)
        setup = self.check_setup()
        self.warm_up(warmup_min)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9]+", "-", self.condition).strip("-")[:40] or "run"
        stem = self.out_dir / f"led_pulse_sweep_{stamp}_{slug}"
        h5_path, csv_path = stem.with_suffix(".h5"), stem.with_suffix(".csv")
        print(f"{len(plan)} settings, roughly {self.estimate_s(plan) / 60:.0f} min. Writing {h5_path}")
        fields: Optional[List[str]] = None
        with h5py.File(h5_path, "w") as h5, open(csv_path, "w", newline="") as fh:
            h5.attrs.update(
                condition=self.condition, note=self.note, started=dt.datetime.now().isoformat(),
                nominal_only=nominal_only, pulses_per_setting=pulses or 0, warmup_min=warmup_min,
                lock_scale=self.lock_scale, plan_json=json.dumps(plan), setup_json=json.dumps(setup),
                config_json=json.dumps(dict(capture_s=self.capture_s, min_segments=self.min_segments,
                                            max_segments=self.max_segments, points=self.points,
                                            nominal_every=self.nominal_every)),
                scope_settings_json=json.dumps(self.scope.settings(), default=str),
            )
            writer = None
            t_start = time.monotonic()
            try:
                for i, item in enumerate(plan):
                    stamp_utc = dt.datetime.now(dt.timezone.utc).isoformat()
                    try:
                        res = self.measure(item)
                    except InstrumentError as exc:
                        print(f"[{i + 1}/{len(plan)}] {item} FAILED: {exc}")
                        self.led.output = False
                        row = dict(index=i, time_utc=stamp_utc, **item, error=str(exc))
                    else:
                        g = h5.create_group(f"points/{i:05d}")
                        g.create_dataset("pd_codes", data=res["codes"], compression="gzip")
                        g.create_dataset("pd_time_tags_s", data=res["tags"])
                        g.create_dataset("ttl_codes", data=res["ttl_codes"], compression="gzip")
                        g.attrs.update(time_utc=stamp_utc, pd_preamble=res["preamble"],
                                       ttl_preamble=res["ttl_preamble"], **item,
                                       readback_json=json.dumps(res["readback"], default=str))
                        for k, v in res["stats"].items():
                            g.attrs[k] = v
                        h5.flush()
                        row = dict(index=i, time_utc=stamp_utc, **item, error="", **res["stats"],
                                   **{f"rb_{k}": v for k, v in res["readback"].items()
                                      if k in ("pulse_on_time_s", "pulse_off_time_s", "pulse_brightness_pct",
                                               "measured_current_a")})
                        st = res["stats"]
                        print(f"[{i + 1}/{len(plan)}] {item['kind']:7s} on {item['on_s']*1e6:7.1f} us  "
                              f"off {item['off_s']*1e3:6.1f} ms  I {item['current_a']*1e3:7.1f} mA  ->  "
                              f"plateau {st['plateau_v_mean']*1e3:9.3f} mV (+/- {st['plateau_v_std']*1e3:.3f})  "
                              f"delay {st['delay_s_mean']*1e6:6.1f} us  lit {st['width_s_mean']*1e6:7.1f} us  "
                              f"x{st['segments']}  elapsed {(time.monotonic() - t_start) / 60:.1f} min")
                    if writer is None:
                        fields = list(row.keys()) + [k for k in ("error",) if k not in row]
                        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                        writer.writeheader()
                    writer.writerow(row)
                    fh.flush()
            finally:
                self.led.output = False
                h5.attrs["finished"] = dt.datetime.now().isoformat()
        print(f"Done. {h5_path}\n      {csv_path}")
        return h5_path


def _key(on_s: float, off_s: float, current_a: float) -> Tuple[float, float, float]:
    """Setting key rounded to 6 significant figures, so values from different runs match."""
    return tuple(float(f"{float(x):.6g}") for x in (on_s, off_s, current_a))  # type: ignore[return-value]


def pulses_on_record(csv_paths: Sequence[Path]) -> Dict[Tuple[float, float, float], int]:
    """Count the grid pulses already recorded per (ON s, OFF s, current A) in earlier run CSVs."""
    import glob

    have: Dict[Tuple[float, float, float], int] = {}
    # expand wildcards here: PowerShell passes "run_*.csv" through to Python unexpanded
    paths = [m for p in csv_paths for m in (sorted(glob.glob(str(p))) if any(c in str(p) for c in "*?[") else [p])]
    if not paths:
        raise FileNotFoundError(f"no CSV files match {[str(p) for p in csv_paths]}")
    for path in paths:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("kind") == "grid" and not r.get("error") and r.get("segments"):
                    k = _key(float(r["on_s"]), float(r["off_s"]), float(r["current_a"]))
                    have[k] = have.get(k, 0) + int(float(r["segments"]))
    return have


def _floats(text: str) -> List[float]:
    """Parse a comma-separated list of numbers for the command line."""
    return [float(x) for x in text.split(",") if x.strip()]


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--condition", required=True,
                    help='free-text label for the test conditions, e.g. "bench, M625F2"')
    ap.add_argument("--note", default="", help="free-text note stored with the run")
    ap.add_argument("--nominal-only", action="store_true", help="only the 4 nominal cases + dark")
    ap.add_argument("--repeats", type=int, default=1, help="nominal blocks with --nominal-only")
    ap.add_argument("--out", type=Path, default=None, help="output folder")
    ap.add_argument("--max-segments", type=int, default=50, help="most pulses captured per setting")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and time estimate only")
    ap.add_argument("--on-us", type=_floats, default=None, help="comma-separated ON times in us")
    ap.add_argument("--off-ms", type=_floats, default=None, help="comma-separated OFF times in ms")
    ap.add_argument("--currents-ma", type=_floats, default=None, help="comma-separated currents in mA")
    ap.add_argument("--pulses", type=int, default=None,
                    help="pulses per setting, captured in chunks of --max-segments (500 if not given); "
                         "with --nominal-only also locks the volts/division per current")
    ap.add_argument("--have", type=Path, nargs="+", default=None,
                    help="earlier run CSVs: with --pulses, measure only the pulses still missing per grid setting")
    ap.add_argument("--lock-scale", action="store_true",
                    help="autorange once per current, then keep that volts/division "
                         "(only where every ON time at a current reaches the full plateau)")
    ap.add_argument("--scale-mv", default="",
                    help='fixed volts/division per current, e.g. "99:64,499:256" (mA:mV/div); implies locking')
    ap.add_argument("--warmup-min", type=float, default=0.0,
                    help="minutes of pulsing on the nominal cases before measuring (20 recommended)")
    args = ap.parse_args(argv)
    if args.pulses and args.max_segments == 50:
        args.max_segments = DSOX1204A.MAX_SEGMENTS
    fixed = {float(c) * 1e-3: float(v) * 1e-3
             for c, v in (pair.split(":") for pair in args.scale_mv.split(",") if pair.strip())}
    # Lock automatically only for the nominal cases: in a grid the first setting at a current is
    # its shortest ON time (little or no light), and a scale locked there would clip longer pulses.
    lock = args.lock_scale or bool(args.pulses and args.nominal_only)
    have = pulses_on_record(args.have) if args.have else None
    if have is not None:
        print(f"{len(have)} grid settings on record in --have, {sum(have.values())} pulses")
    grid = dict(
        on_times_s=[x * 1e-6 for x in args.on_us] if args.on_us else ON_TIMES_S,
        off_times_s=[x * 1e-3 for x in args.off_ms] if args.off_ms else OFF_TIMES_S,
        currents_a=[x * 1e-3 for x in args.currents_ma] if args.currents_ma else CURRENTS_A,
    )

    if args.dry_run:
        sweep = LEDPulseSweep.__new__(LEDPulseSweep)
        LEDPulseSweep.__init__(sweep, None, None, max_segments=args.max_segments, **grid)  # type: ignore[arg-type]
        plan = sweep.plan(nominal_only=args.nominal_only, repeats=args.repeats, pulses=args.pulses, have=have)
        pulses = sum(p.get("want_segments") or sweep.segments_for(p["on_s"] + p["off_s"])
                     for p in plan if p["kind"] != "dark")
        print(f"{len(plan)} captures ({sum(p['kind'] == 'grid' for p in plan)} grid), {pulses} pulses, "
              f"roughly {sweep.estimate_s(plan) / 60 + args.warmup_min:.0f} min"
              + (f" including {args.warmup_min:g} min warm-up" if args.warmup_min else "")
              + (f"; volts/division locked per current" if lock else ""))
        return
    with DC2200() as led, DSOX1204A() as scope:
        LEDPulseSweep(led, scope, out_dir=args.out, condition=args.condition, note=args.note,
                      max_segments=args.max_segments, lock_scale=lock, fixed_scales_v=fixed,
                      **grid).run(nominal_only=args.nominal_only, repeats=args.repeats, pulses=args.pulses,
                                  warmup_min=args.warmup_min, have=have)


if __name__ == "__main__":
    main()
