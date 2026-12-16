"""Small data contracts for original sample indices and physical values."""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np


@dataclass(frozen=True)
class BeatAnnotation:
    sample: int
    source_symbol: str
    label: str


@dataclass(frozen=True)
class RecordingWindow:
    dataset: str
    version: str
    record_id: str
    patient_group: str
    fs: float
    start_sample: int
    signal_mv: np.ndarray  # [lead, sample]
    lead_names: tuple[str, ...]
    original_units: tuple[str, ...]
    beats: tuple[BeatAnnotation, ...]
    ignored_annotations: dict[str, int]

    def __post_init__(self) -> None:
        s = self.signal_mv
        if not math.isfinite(self.fs) or self.fs <= 0 or self.start_sample < 0:
            raise ValueError("Invalid source timebase")
        if s.ndim != 2 or s.shape[1] == 0 or s.shape[0] == 0:
            raise ValueError("Signal must have shape [lead, sample]")
        if len(self.lead_names) != s.shape[0] or len(self.original_units) != s.shape[0]:
            raise ValueError("Missing lead metadata")
        if not np.isfinite(s).all():
            raise ValueError("Non-finite signal: segment/quality mask required before analysis")
        ids = [beat.sample for beat in self.beats]
        if ids != sorted(ids) or any(not self.start_sample <= x < self.end_sample for x in ids):
            raise ValueError("Reference beats must be sorted on source window")

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.signal_mv.shape[1]


def to_mv(values: np.ndarray, unit: str) -> np.ndarray:
    unit = unit.strip().lower().replace("µ", "u").replace("μ", "u")
    factors = {"v": 1000.0, "mv": 1.0, "uv": 0.001}
    if unit not in factors:
        raise ValueError(f"Unknown physical unit {unit!r}, refusing to guess")
    return np.asarray(values, dtype=np.float64) * factors[unit]


@dataclass(frozen=True)
class SampleMap:
    """Map local source/target coordinates; retain original source origin separately."""
    source_fs: float
    target_fs: float
    source_origin: int = 0

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.source_fs, self.target_fs)):
            raise ValueError("Rates must be positive and finite")
        if self.source_origin < 0:
            raise ValueError("Invalid source origin")

    @property
    def ratio(self) -> Fraction:
        return Fraction(str(self.target_fs)) / Fraction(str(self.source_fs))

    @staticmethod
    def _round_half_up(n: int, d: int) -> int:
        return (2*n+d)//(2*d)

    def source_to_target(self, sample: int) -> int:
        local = sample-self.source_origin
        if local < 0:
            raise ValueError("Source point is before window")
        r = self.ratio
        return self._round_half_up(local*r.numerator, r.denominator)

    def target_to_source(self, sample: int) -> int:
        if sample < 0:
            raise ValueError("Negative target point")
        r = self.ratio
        return self.source_origin+self._round_half_up(sample*r.denominator, r.numerator)


def resample_contiguous(window: RecordingWindow, target_fs: float) -> tuple[np.ndarray, SampleMap]:
    """Research-only polyphase resampling of finite windows; no gap bridging."""
    from scipy.signal import resample_poly
    sm = SampleMap(window.fs, target_fs, window.start_sample)
    r = sm.ratio
    x = resample_poly(window.signal_mv, r.numerator, r.denominator, axis=-1)
    return x, sm
