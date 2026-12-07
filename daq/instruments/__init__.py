# -*- coding: utf-8 -*-
"""Benchtop instrument drivers (non-Presto hardware reached over VISA)."""

from ..triggers import trigger_for
from ._visa import (
    InstrumentError,
    VisaInstrument,
    probe_visa_resources,
    visa_backend_info,
)
from .dc2200 import DC2200
from .dsox1204a import DSOX1204A, Waveform
from .function_generator import Agilent33220A

__all__ = [
    "Agilent33220A",
    "DC2200",
    "DSOX1204A",
    "InstrumentError",
    "VisaInstrument",
    "probe_visa_resources",
    "trigger_for",
    "visa_backend_info",
    "Waveform",
]
