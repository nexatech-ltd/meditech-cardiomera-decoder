#!/usr/bin/env python3
"""
Smoke test: generate a synthetic CardioMera recording, run the full decode
pipeline, and check the recovered signal is a plausible ECG. No real data / PHI.
"""
import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import meditech_decode as md
import meditech_arrhythmia as ma
from synthetic import write_synthetic


def test_decode_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        info = write_synthetic(d, seconds=20.0, fs=300, channels=3, hr=72)
        ecg = os.path.join(d, "ECG.DAT")
        prg = os.path.join(d, "FC1_PRG.DAT")

        meta = md.parse_prg(prg)
        assert meta.get("patient")                       # metadata parsed
        assert meta.get("recording_start")

        integ = md.analyze_integrity(ecg)
        assert integ["recorded_blocks"] == info["blocks"]
        assert integ["bad_tag_blocks"] == 0
        assert integ["zero_blocks_inside"] == 0

        sig = md.reconstruct(ecg)
        assert sig.shape[1] == 3
        assert sig.shape[0] == info["blocks"] * info["samples_per_block"]

        for method in ("leaky", "butter", "movavg"):
            out = md.correct_baseline(sig, 300, method)
            assert out.shape == sig.shape
            assert np.isfinite(out).all()

        edf = os.path.join(d, "out.edf")
        md.export_edf(md.correct_baseline(sig, 300, "leaky"), meta, edf)
        assert os.path.getsize(edf) > 0


def test_arrhythmia_detects_beats():
    with tempfile.TemporaryDirectory() as d:
        write_synthetic(d, seconds=30.0, fs=300, channels=3, hr=72)
        ecg = os.path.join(d, "ECG.DAT")
        peaks, amps, n = ma.detect_all(ecg, fs=300, channels=3, header_len=13, detect_channel=2)
        # ~72 bpm over 30 s => ~36 beats; allow generous tolerance
        assert 25 <= peaks.size <= 50
        rr, premature, pause = ma.classify(peaks, 300)
        hr = np.median(60 / rr)
        assert 55 <= hr <= 90                            # recovered a physiological rate


if __name__ == "__main__":
    test_decode_roundtrip()
    test_arrhythmia_detects_beats()
    print("smoke tests passed")
