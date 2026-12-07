# -*- coding: utf-8 -*-
"""Keysight InfiniiVision DSOX1204A oscilloscope."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import get_scope_resource
from ._visa import InstrumentError, VisaInstrument


class Waveform:
    """One channel's record as transferred: raw ADC codes plus the preamble scaling.

    Codes are kept, not volts, so a saved record is exactly what the scope sent and costs one
    byte per point. :meth:`volts` and :meth:`times` apply the preamble formulas from the
    programmer's guide (``:WAVeform:PREamble``).

    """

    def __init__(self, codes: np.ndarray, preamble: Sequence[float]) -> None:
        self.codes = codes
        (self.format, self.type, self.points, self.count, self.x_increment, self.x_origin,
         self.x_reference, self.y_increment, self.y_origin, self.y_reference) = preamble
        self.preamble = tuple(float(p) for p in preamble)

    def times(self) -> np.ndarray:
        """Return sample times in seconds relative to the trigger.

        :returns: Array of times, one per point.

        """
        n = np.arange(self.codes.shape[-1])
        return (n - self.x_reference) * self.x_increment + self.x_origin

    def volts(self) -> np.ndarray:
        """Return the record in volts.

        :returns: Array the shape of :attr:`codes`.

        """
        return (self.codes.astype(float) - self.y_reference) * self.y_increment + self.y_origin

    def clipped_fraction(self) -> float:
        """Return the fraction of points at either end of the 8-bit ADC range.

        BYTE transfers code an off-screen sample as 0 or 255, so any appreciable fraction means
        the vertical scale cut the signal and the record cannot be trusted.

        :returns: Fraction of points at a rail, from 0 to 1.

        """
        return float(np.mean((self.codes <= 0) | (self.codes >= 255)))


class DSOX1204A(VisaInstrument):
    """Keysight InfiniiVision DSOX1204A, controlled over USB (or LAN) with SCPI.

    Commands follow the *InfiniiVision 1200 X-Series and EDUX1052A/G Oscilloscopes
    Programmer's Guide* (Keysight 9018-07747), whose model table lists the DSOX1204A.
    Facts from it that shape this driver:

    - Analog inputs are 1 MOhm only (``:CHANnel<n>:IMPedance`` accepts ``ONEMeg`` alone).
    - The EXT TRIG input has two ranges, 1.6 V and 8 V; a 5 V TTL line needs 8 V.
    - Segmented memory (2 to 500 segments) needs the SGM license -- see
      :meth:`has_segmented_memory`.
    - Averaging takes 2 to 65536 acquisitions.

    The scope has no output to make safe, so :meth:`safe_state` only stops acquisition.

    :param resource: Explicit VISA resource string. When ``None``, uses ``DAQ_SCOPE_RESOURCE``
        and otherwise autodiscovers by ``*IDN?``.
    :param timeout_ms: VISA I/O timeout in milliseconds. :meth:`digitize` raises it for the
        duration of a long acquisition.
    :param backend: PyVISA backend spec. Defaults to ``DAQ_VISA_BACKEND``.
    :param transcript_path: Optional path to a SCPI transcript file.

    """

    IDN_KEYWORDS = ("DSOX1204",)
    RESOURCE_HINTS = ("0x2A8D::0x0386",)
    ENV_VAR = "DAQ_SCOPE_RESOURCE"
    ERROR_QUERY = ":SYSTem:ERRor?"
    MAX_SEGMENTS: int = 500
    EXTERNAL_RANGES_V: Tuple[float, ...] = (1.6, 8.0)

    def __init__(
        self,
        resource: Optional[str] = None,
        *,
        timeout_ms: int = 10000,
        backend: Optional[str] = None,
        transcript_path: Optional[str] = None,
    ) -> None:
        super().__init__(
            resource,
            timeout_ms=timeout_ms,
            backend=backend,
            transcript_path=transcript_path,
        )
        self._timeout_ms = timeout_ms

    @classmethod
    def env_resource(cls) -> Optional[str]:
        """Return the resource configured via ``DAQ_SCOPE_RESOURCE``.

        :returns: The configured resource string, or ``None``.

        """
        return get_scope_resource()

    # ------------------------------------------------------------------ capabilities

    def options(self) -> List[str]:
        """Return the installed licenses reported by ``*OPT?`` (zero fields dropped).

        :returns: License names, e.g. ``['EMBD', 'AUTO', 'SGM', ...]``.

        """
        return [f for f in self.query("*OPT?").split(",") if f.strip() not in ("0", "")]

    def has_segmented_memory(self) -> bool:
        """Return whether the SGM (segmented memory) license is installed.

        :returns: ``True`` when segmented acquisition is available.

        """
        return "SGM" in self.options()

    # ------------------------------------------------------------------ setup

    def configure_channel(
        self,
        channel: int,
        *,
        scale_v: float,
        offset_v: float = 0.0,
        coupling: str = "DC",
        bw_limit: bool = False,
        probe: float = 1.0,
        display: bool = True,
    ) -> None:
        """Set one analog channel's vertical setup.

        :param channel: Channel number, 1 to 4.
        :param scale_v: Volts per division.
        :param offset_v: Voltage at the centre of the screen.
        :param coupling: ``"DC"`` or ``"AC"``.
        :param bw_limit: Whether to enable the ~25 MHz bandwidth-limit filter.
        :param probe: Probe attenuation ratio; ``1`` for a direct BNC connection.
        :param display: Whether the channel is displayed (and therefore acquired).

        """
        ch = f":CHANnel{int(channel)}"
        self.write(f"{ch}:DISPlay {'ON' if display else 'OFF'}")
        self.write(f"{ch}:PROBe {probe}")
        self.write(f"{ch}:COUPling {coupling}")
        self.write(f"{ch}:BWLimit {'ON' if bw_limit else 'OFF'}")
        self.write(f"{ch}:SCALe {scale_v:.6g}")
        self.write(f"{ch}:OFFSet {offset_v:.6g}")

    def channel_scale(self, channel: int) -> float:
        """Return a channel's volts per division as the scope actually set it.

        :param channel: Channel number.
        :returns: Volts per division.

        """
        return self.query_float(f":CHANnel{int(channel)}:SCALe?")

    def configure_edge_trigger(
        self,
        *,
        source: str = "CHANnel2",
        level_v: float = 1.5,
        slope: str = "POSitive",
        sweep: str = "NORMal",
        external_range_v: float = 8.0,
    ) -> None:
        """Trigger on an edge of *source*.

        The default triggers on channel 2, where the DC2200's rear-panel TTL copy of its
        pulse train is recorded anyway. ``source="EXTernal"`` uses the EXT TRIG input
        instead, with its probe ratio forced to 1:1 (the instrument's default had been 10:1,
        which scales every external level by ten).

        :param source: ``"CHANnel<n>"``, ``"EXTernal"`` or ``"LINE"`` (the AC mains).
        :param level_v: Trigger level in volts.
        :param slope: ``"POSitive"`` or ``"NEGative"``.
        :param sweep: ``"NORMal"`` waits for a real trigger; ``"AUTO"`` free-runs without one.
        :param external_range_v: EXT TRIG range, 1.6 or 8 V (8 V for a 5 V TTL line); only
            used when *source* is ``"EXTernal"``.
        :raises ValueError: If *external_range_v* is not one the instrument offers.

        """
        if source.upper().startswith("EXT"):
            if external_range_v not in self.EXTERNAL_RANGES_V:
                raise ValueError(
                    f"external_range_v must be one of {self.EXTERNAL_RANGES_V}, got {external_range_v}"
                )
            self.write(":EXTernal:PROBe 1")
            self.write(f":EXTernal:RANGe {external_range_v}V")
        self.write(":TRIGger:MODE EDGE")
        self.write(f":TRIGger:EDGE:SOURce {source}")
        if not source.upper().startswith("LINE"):     # the AC-line trigger has no level or slope
            self.write(f":TRIGger:EDGE:SLOPe {slope}")
            self.write(f":TRIGger:EDGE:LEVel {level_v}")
        self.trigger_sweep = sweep

    @property
    def trigger_sweep(self) -> str:
        """Trigger sweep mode, ``NORM`` or ``AUTO``.

        :returns: The current sweep mode.

        """
        return self.query(":TRIGger:SWEep?")

    @trigger_sweep.setter
    def trigger_sweep(self, sweep: str) -> None:
        """Set the trigger sweep mode.

        :param sweep: ``"NORMal"`` or ``"AUTO"``.

        """
        self.write(f":TRIGger:SWEep {sweep}")

    def configure_timebase(self, *, scale_s: float, position_s: float = 0.0, reference: str = "LEFT") -> None:
        """Set the horizontal scale.

        With ``reference="LEFT"`` the trigger sits one division from the left edge, leaving
        one division of pre-trigger baseline and nine after.

        :param scale_s: Seconds per division.
        :param position_s: Delay of the reference point from the trigger, in seconds.
        :param reference: ``"LEFT"``, ``"CENTer"`` or ``"RIGHt"``.

        """
        self.write(f":TIMebase:REFerence {reference}")
        self.write(f":TIMebase:SCALe {scale_s:.6g}")
        self.write(f":TIMebase:POSition {position_s:.6g}")

    def configure_acquisition(self, *, segments: Optional[int] = None, average: Optional[int] = None) -> None:
        """Choose how the next acquisition is taken.

        :param segments: Capture this many triggers as separate segments (2 to 500, needs the
            SGM license). ``None`` takes one real-time record.
        :param average: Average this many triggers into one record (2 to 65536). Cannot be
            combined with *segments*.
        :raises ValueError: If both are given or a count is out of range.

        """
        if segments is not None and average is not None:
            raise ValueError("segments and average are mutually exclusive")
        if segments is not None:
            if not 2 <= int(segments) <= self.MAX_SEGMENTS:
                raise ValueError(f"segments must be 2 to {self.MAX_SEGMENTS}, got {segments}")
            self.write(":ACQuire:MODE SEGMented")
            self.write(":ACQuire:TYPE NORMal")
            self.write(f":ACQuire:SEGMented:COUNt {int(segments)}")
        else:
            self.write(":ACQuire:MODE RTIMe")
            if average is not None:
                if not 2 <= int(average) <= 65536:
                    raise ValueError(f"average must be 2 to 65536, got {average}")
                self.write(":ACQuire:TYPE AVERage")
                self.write(f":ACQuire:COUNt {int(average)}")
            else:
                self.write(":ACQuire:TYPE NORMal")

    # ------------------------------------------------------------------ acquisition

    RUN_BIT: int = 8
    """``:OPERegister:CONDition?`` bit that is set while an acquisition is running."""

    def digitize(self, *, timeout_s: float = 10.0, poll_s: float = 0.02) -> float:
        """Take one acquisition (one record, or one full set of segments) and wait for it.

        Starts a ``:SINGle`` acquisition and polls the operation-condition register until the
        Run bit clears. Polling, rather than ``:DIGitize`` followed by a blocking ``*OPC?``,
        keeps every USB transaction short: with no trigger arriving, a blocking read stalls
        until the USB layer itself fails with a protocol error that leaves the session
        wedged, whereas a poll times out cleanly and stops the acquisition.

        Every displayed channel is acquired; turn channels on or off with
        :meth:`configure_channel`.

        :param timeout_s: Longest time to wait for the acquisition.
        :param poll_s: Interval between status polls.
        :raises InstrumentError: If the acquisition does not complete in time -- in NORMal
            sweep that means no trigger arrived.
        :returns: Seconds the acquisition took.

        """
        self.query(":TER?")                    # read-to-clear the "triggered" event
        self.write(":SINGle")
        start = time.monotonic()
        while True:
            if not int(self.query_float(":OPERegister:CONDition?")) & self.RUN_BIT:
                return time.monotonic() - start
            if time.monotonic() - start > timeout_s:
                self.write(":STOP")
                raise InstrumentError(
                    f"DSOX1204A acquisition did not complete within {timeout_s} s -- no trigger? "
                    f"(trigger source {self.query(':TRIGger:EDGE:SOURce?')}, "
                    f"level {self.query(':TRIGger:EDGE:LEVel?')} V)"
                )
            time.sleep(poll_s)

    def segment_count(self) -> int:
        """Return how many segments the last segmented acquisition holds.

        :returns: Number of acquired segments.

        """
        return int(self.query_float(":WAVeform:SEGMented:COUNt?"))

    def select_segment(self, index: int) -> float:
        """Make segment *index* (1-based) current for waveform transfer.

        :param index: Segment number, 1 to :meth:`segment_count`.
        :returns: The segment's time tag in seconds since the first segment's trigger.

        """
        self.write(f":ACQuire:SEGMented:INDex {int(index)}")
        return self.query_float(":WAVeform:SEGMented:TTAG?")

    def prepare_transfer(self, *, points: int = 1000) -> None:
        """Set the transfer format: unsigned bytes, *points* points per record.

        :param points: Points per record; 100, 250, 500 or 1000 in NORMal points mode.

        """
        self.write(":WAVeform:FORMat BYTE")
        self.write(":WAVeform:UNSigned ON")
        self.write(":WAVeform:POINts:MODE NORMal")
        self.write(f":WAVeform:POINts {int(points)}")

    def read_waveform(self, channel: int) -> Waveform:
        """Transfer the current record of *channel* (call :meth:`prepare_transfer` first).

        :param channel: Analog channel number.
        :returns: The record with its scaling preamble.

        """
        self.write(f":WAVeform:SOURce CHANnel{int(channel)}")
        preamble = [float(x) for x in self.query(":WAVeform:PREamble?").split(",")]
        self._require_open()
        codes = self._instr.query_binary_values(":WAVeform:DATA?", datatype="B", container=np.array)
        self._log(f"QUERY  :WAVeform:DATA? (CHANnel{channel})\n  -> {len(codes)} bytes")
        return Waveform(np.asarray(codes, dtype=np.uint8), preamble)

    def read_segments(self, channel: int, indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, Waveform]:
        """Transfer several segments of one channel.

        :param channel: Analog channel number.
        :param indices: Segment numbers (1-based) to read.
        :returns: ``(codes, time_tags, first)`` -- a ``(len(indices), points)`` uint8 array,
            the segments' time tags in seconds, and the first segment as a :class:`Waveform`
            carrying the shared preamble.

        """
        # The per-segment loop bypasses write()'s error-queue bracketing: that adds two round
        # trips per command and made transfer ~100 ms/segment. The queue is checked once after
        # the loop instead, so a rejected command still raises.
        self._drain_errors()
        self.write(f":WAVeform:SOURce CHANnel{int(channel)}")
        instr = self._instr
        rows, tags, first = [], [], None
        for index in indices:
            instr.write(f":ACQuire:SEGMented:INDex {int(index)}")
            tags.append(float(instr.query(":WAVeform:SEGMented:TTAG?")))
            if first is None:
                preamble = [float(x) for x in instr.query(":WAVeform:PREamble?").split(",")]
            codes = instr.query_binary_values(":WAVeform:DATA?", datatype="B", container=np.array)
            codes = np.asarray(codes, dtype=np.uint8)
            if first is None:
                first = Waveform(codes, preamble)
            rows.append(codes)
        self._log(f"READ   {len(rows)} segments of CHANnel{channel}")
        response = self._raw_query(self.ERROR_QUERY)
        if not self._is_no_error(response):
            raise InstrumentError(f"DSOX1204A segment transfer of CHANnel{channel} failed: {response}")
        return np.vstack(rows), np.asarray(tags), first

    # ------------------------------------------------------------------ lifecycle

    def safe_state(self) -> None:
        """Stop acquiring; the scope has no output that could need turning off."""
        self.write(":STOP")

    def save_setup(self, path: str) -> None:
        """Save the scope's complete front-panel setup to *path* (``:SYSTem:SETup?``).

        :param path: File to write the binary setup block to.

        """
        self._require_open()
        block = self._instr.query_binary_values(":SYSTem:SETup?", datatype="B", container=bytes)
        with open(os.fspath(path), "wb") as fh:
            fh.write(block)

    def settings(self) -> Dict[str, Any]:
        """Return the acquisition-relevant setup, read back from the instrument.

        :returns: Flat mapping of setting name to scalar value.

        """
        state = super().settings()
        state.update(
            timebase_scale_s=self.query_float(":TIMebase:SCALe?"),
            timebase_position_s=self.query_float(":TIMebase:POSition?"),
            acquire_mode=self.query(":ACQuire:MODE?"),
            acquire_type=self.query(":ACQuire:TYPE?"),
            trigger_source=self.query(":TRIGger:EDGE:SOURce?"),
            trigger_level_v=self.query_float(":TRIGger:EDGE:LEVel?"),
            trigger_sweep=self.trigger_sweep,
            external_range_v=self.query_float(":EXTernal:RANGe?"),
        )
        for ch in (1, 2):
            state[f"ch{ch}_scale_v"] = self.channel_scale(ch)
            state[f"ch{ch}_offset_v"] = self.query_float(f":CHANnel{ch}:OFFSet?")
        return state
