"""L2D/dataset.py — Self-contained bearing fault dataset loader.

Follows the SAReL data_fft.py pattern:
- Reads manifest JSON (train.json / val.json / test_*.json)
- Loads raw .npy/.npz vibration segments
- Computes single-sided physical amplitude spectrum in-worker
- Outputs (spectrum [1, L//2], label, condition_id) triples

Zero dependency on any directory outside L2D.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset

from L2D.utils import FAULT_VIEW_READABLE_PROFILES, METHOD_PROFILE, SAE_PROFILE, SDE_PROFILE, file_sha256

# ---------------------------------------------------------------------------
# Signal I/O helpers
# ---------------------------------------------------------------------------


def _flatten_signal(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value).squeeze()
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D signal, got shape {arr.shape}.")
    arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("Signal contains NaN or infinity.")
    return arr


def load_signal(path: str | Path) -> np.ndarray:
    """Load a .npy or .npz signal file and return a flat float32 array."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return _flatten_signal(np.load(path, allow_pickle=False))
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            key = "signal" if "signal" in payload else sorted(payload.files)[0]
            return _flatten_signal(payload[key])
    raise ValueError(f"Unsupported signal file extension: {ext}")


def extract_segment(signal: np.ndarray, start: int, length: int) -> np.ndarray:
    """Extract from a continuous recording; reject invalid bounds."""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    length = int(length)
    if length <= 0:
        raise ValueError("segment length must be positive")
    start = int(start)
    if start < 0 or start + length > signal.size:
        raise ValueError(
            f"Window [{start}, {start + length}) exceeds recording length {signal.size}."
        )
    return signal[start : start + length]


# ---------------------------------------------------------------------------
# Single-sided physical amplitude spectrum
# ---------------------------------------------------------------------------


def amplitude_spectrum_np(segment: np.ndarray, unit_rms: bool = False) -> np.ndarray:
    """Single-sided physical amplitude spectrum (numpy, CPU, for Dataset workers).

    Steps:
      1. Demean (center the signal)
      2. rfft and normalize by N=L
      3. Double positive non-DC, non-Nyquist bins (single-sided convention)
      4. Return the first L//2 points (drop Nyquist)

    Args:
      segment: float32 array of shape (L,) with L even.

    Returns:
      float32 array of shape (L//2,).
    """
    working = np.asarray(segment, dtype=np.float32)
    L = working.shape[0]
    if working.ndim != 1 or L < 2 or L % 2:
        raise ValueError("FFT input must be a 1D waveform with positive even length.")
    working = working - working.mean()
    if unit_rms:
        rms = np.sqrt(np.mean(working.astype(np.float64) ** 2))
        working = working / max(float(rms), 1e-8)
    spec = np.fft.rfft(working)
    amp = np.abs(spec) / float(L)
    # Double positive non-DC non-Nyquist bins to match physical single-sided convention
    if amp.shape[0] > 2:
        amp[1:-1] *= 2.0
    # Drop the Nyquist point (last element of rfft output), keep L//2 bins
    return amp[:-1].astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class BearingWaveformDataset(Dataset):
    """Shared raw waveform input for SEED and ERM.

    Reads a SAReL-format manifest JSON file. Each sample entry must contain:
      - signal_path: relative or absolute path to the .npy/.npz slice
      - start: integer sample offset within the recording
      - length: segment length in samples (must equal segment_length)
      - label: integer class index
      - condition_id: (optional) integer domain/condition index

    Legacy manifests describe cached windows: `start` is provenance only.
    For a continuous .npy/.npz record, explicitly set `signal_layout=recording`
    in the manifest or entry; then `start` is used to extract the window.
    Outputs ``(waveform [1,L], label, condition_id)``. The manifest entry
    and its index retain sample/record provenance for SEED segmentation.
    """

    def __init__(self, manifest_path: str | Path, segment_length: int = 2048):
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest_dir = self.manifest_path.parent
        self.segment_length = int(segment_length)
        if self.segment_length < 2 or self.segment_length % 2:
            raise ValueError("segment_length must be positive and even.")
        self.spectrum_len = self.segment_length // 2

        with self.manifest_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        self.meta = meta

        self.samples: List[dict] = list(meta.get("segments", []))
        if not self.samples:
            raise ValueError(f"No segments found in manifest: {self.manifest_path}")

        self.label_names: List[str] = list(meta.get("label_names", []))
        self.condition_names: List[str] = list(meta.get("condition_names", []))
        if "sampling_rate" not in meta:
            raise ValueError(f"Manifest must define sampling_rate: {self.manifest_path}")
        self.sampling_rate: int = int(meta["sampling_rate"])
        if self.sampling_rate <= 0:
            raise ValueError(f"sampling_rate must be positive: {self.manifest_path}")
        if not self.label_names or len(set(self.label_names)) != len(self.label_names):
            raise ValueError(f"Missing or duplicate label_names: {self.manifest_path}")
        for entry in self.samples:
            label = int(entry["label"])
            if not 0 <= label < len(self.label_names):
                raise ValueError(f"Label {label} outside label_names in {self.manifest_path}")
            if "label_name" in entry and entry["label_name"] != self.label_names[label]:
                raise ValueError(f"Inconsistent label_name for label {label}.")
            if int(entry.get("length", self.segment_length)) != self.segment_length:
                raise ValueError(
                    "Requested length differs from manifest; re-export real windows first."
                )

    def __len__(self) -> int:
        return len(self.samples)

    def waveform(self, index: int) -> np.ndarray:
        sample = self.samples[index]

        signal_path = Path(str(sample["signal_path"]).replace("\\", "/"))
        if not signal_path.is_absolute():
            signal_path = self.manifest_dir / signal_path

        signal = load_signal(signal_path)
        layout = sample.get("signal_layout", self.meta.get("signal_layout", "window"))
        if layout == "recording":
            return extract_segment(signal, sample.get("start", 0), self.segment_length)
        if layout != "window":
            raise ValueError(f"Unknown signal_layout: {layout}")
        if signal.size != self.segment_length:
            raise ValueError(
                f"Cached window {signal_path} has {signal.size} points; expected {self.segment_length}."
            )
        return signal

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        x = torch.from_numpy(self.waveform(index).copy()).unsqueeze(0)
        y = torch.tensor(int(sample["label"]), dtype=torch.long)
        cid = torch.tensor(int(sample.get("condition_id", 0)), dtype=torch.long)
        return x, y, cid


class BearingSpectrumDataset(BearingWaveformDataset):
    """Identical FFT for real and generated waveforms; shape [1, L//2]."""

    def __getitem__(self, index):
        sample = self.samples[index]
        spectrum = amplitude_spectrum_np(self.waveform(index),
                                        getattr(self, "spectrum_normalization", "physical") == "unit_rms")
        return (
            torch.from_numpy(spectrum).unsqueeze(0),
            torch.tensor(int(sample["label"]), dtype=torch.long),
            torch.tensor(int(sample.get("condition_id", 0)), dtype=torch.long),
        )


class GeneratedSpectrumDataset(Dataset):
    """SEED .npz: waveforms [N,1,L] in original units, labels [N], metadata JSON."""

    def __init__(self, path, reference: BearingWaveformDataset):
        with np.load(path, allow_pickle=False) as data:
            self.waveforms = np.asarray(data["waveforms"], dtype=np.float32)
            labels = data["labels"]
            if not np.issubdtype(labels.dtype, np.integer):
                raise ValueError("Generated labels must have integer dtype.")
            self.labels = labels.astype(np.int64)
            self.meta = json.loads(str(data["metadata"].item()))
        if (
            self.meta.get("method") == "SEED-bearing"
            and self.meta.get("sae_profile") != SAE_PROFILE
        ):
            raise ValueError(
                "SEED data predates the SAE correction. Regenerate from the sae stage."
            )
        if self.meta.get("method") == "SEED-fault-views":
            if self.meta.get("method_profile") not in FAULT_VIEW_READABLE_PROFILES:
                raise ValueError("Unsupported fault-view method profile; regenerate with its pipeline.")
        elif self.meta.get("method_profile") != METHOD_PROFILE or self.meta.get("sde_profile") != SDE_PROFILE:
            raise ValueError(
                "Generated data predates the current SEED method profile. "
                "Regenerate from the sde stage."
            )
        self.label_names = self.meta["label_names"]
        self.condition_names = reference.condition_names
        self.sampling_rate = int(self.meta["sampling_rate"])
        self.segment_length = reference.segment_length
        if (
            self.label_names != reference.label_names
            or self.sampling_rate != reference.sampling_rate
        ):
            raise ValueError("Generated data label mapping or sampling rate differs from source.")
        if self.meta.get("waveform_units") != "original":
            raise ValueError(
                "Generated data must be inverse-normalized to original waveform units."
            )
        source_hash = file_sha256(reference.manifest_path)
        if self.meta.get("source_manifest_sha256") != source_hash:
            raise ValueError("Generated data belongs to a different source training manifest.")
        if self.waveforms.shape != (len(self.labels), 1, self.segment_length) or not len(
            self.labels
        ):
            raise ValueError("Generated waveform shape must be non-empty [N,1,L].")
        if self.labels.ndim != 1 or np.any(
            (self.labels < 0) | (self.labels >= len(self.label_names))
        ):
            raise ValueError("Generated labels are invalid.")
        if not np.isfinite(self.waveforms).all():
            raise ValueError("Generated waveforms contain non-finite values.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        x = amplitude_spectrum_np(self.waveforms[index, 0],
                                 getattr(self, "spectrum_normalization", "physical") == "unit_rms")
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(self.labels[index]), torch.tensor(-1)


def validate_compatible(source: BearingWaveformDataset, other: BearingWaveformDataset):
    if source.label_names != other.label_names:
        raise ValueError(f"Label mapping mismatch: {other.manifest_path}")
    if source.sampling_rate != other.sampling_rate:
        raise ValueError(f"Sampling rate mismatch: {other.manifest_path}")


def validate_single_source(dataset: BearingWaveformDataset):
    """Enforce one source ID and, when supplied, its declared source condition."""
    ids = {int(sample.get("condition_id", 0)) for sample in dataset.samples}
    if any(cid < 0 for cid in ids):
        raise ValueError(
            "Source condition IDs must be nonnegative; -1 is reserved for generated data."
        )
    if len(ids) != 1:
        raise ValueError("This single-source experiment requires one source condition_id.")
    expected = dataset.meta.get("source_conditions")
    if expected:
        if not isinstance(expected, list) or len(expected) != 1:
            raise ValueError("source_conditions must declare exactly one source condition.")
        for sample in dataset.samples:
            cid = int(sample.get("condition_id", 0))
            by_id = dataset.condition_names[cid] if cid < len(dataset.condition_names) else None
            explicit = sample.get("condition")
            if explicit is not None and by_id is not None and str(explicit) != str(by_id):
                raise ValueError("Sample condition is inconsistent with its condition_id.")
            actual = explicit if explicit is not None else by_id
            if actual is None or str(actual) != str(expected[0]):
                raise ValueError(
                    f"Training sample condition {actual!r} does not match declared source {expected[0]!r}."
                )
    return ids


