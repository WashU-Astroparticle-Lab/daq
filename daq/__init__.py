from .calibrations import (
    CalibrationWarning,
    FilterOffsetWarning,
    amp_to_power_dbm,
    amp_to_power_dbm_hz,
    min_verified_amp,
    verified_amp_range,
    nominal_fridge_loss,
    power_dbm_to_amp,
)
from .instruments import DSOX1204A, Agilent33220A, DC2200, InstrumentError
from .triggers import resolve_trigger_states, trigger_for

# The Presto measurements need the vendor ``presto`` package, which only the acquisition
# machines have. Benchtop work (``daq.instruments``, ``daq.bench``) does not, so a laptop
# driving the DC2200 and an oscilloscope can still ``import daq``; only a missing ``presto``
# is tolerated -- any other import failure is a real bug and still raises.
try:
    from .measurements import (
        BiasHunt,
        LEDPulsedRamp,
        QCTrace,
        RabiAmp,
        RabiTime,
        T1,
        StdDevSweep,
        Sweep,
        SweepFreqAndDC,
        SweepPower,
        TimeStream,
        TwoTonePower,
    )
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] != "presto":
        raise
    import warnings as _warnings

    _warnings.warn(
        "presto is not installed: daq.measurements is unavailable on this machine "
        "(daq.instruments and daq.bench still work).",
        ImportWarning,
        stacklevel=2,
    )
    PRESTO_AVAILABLE = False
else:
    PRESTO_AVAILABLE = True

__all__ = [
    "PRESTO_AVAILABLE",
    "DSOX1204A",
    "CalibrationWarning",
    "FilterOffsetWarning",
    "amp_to_power_dbm",
    "amp_to_power_dbm_hz",
    "min_verified_amp",
    "verified_amp_range",
    "nominal_fridge_loss",
    "power_dbm_to_amp",
    "Agilent33220A",
    "DC2200",
    "InstrumentError",
    "resolve_trigger_states",
    "trigger_for",
]
if PRESTO_AVAILABLE:
    __all__ += [
        "BiasHunt",
        "LEDPulsedRamp",
        "QCTrace",
        "RabiAmp",
        "RabiTime",
        "T1",
        "StdDevSweep",
        "Sweep",
        "SweepFreqAndDC",
        "SweepPower",
        "TimeStream",
        "TwoTonePower",
    ]
