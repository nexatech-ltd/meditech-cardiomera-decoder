#!/usr/bin/env python3
"""
Generate a SYNTHETIC CardioMera-format recording (no PHI) for tests and docs.

Produces byte-for-byte compatible ECG.DAT (1024-byte blocks, 13-byte header,
interleaved int8 deltas) and a minimal FC1_PRG.DAT, so the real decoder can be
exercised without any patient data.
"""
import struct
import datetime
import numpy as np

BLOCK_SIZE = 1024
DELPHI_EPOCH = datetime.datetime(1899, 12, 30)


def _beat_template(fs):
    """One synthetic PQRST complex as an array of ADC counts (~0.8 s)."""
    t = np.arange(int(0.8 * fs)) / fs

    def g(center, width, amp):
        return amp * np.exp(-((t - center) ** 2) / (2 * width ** 2))

    p = g(0.13, 0.018, 90)                       # P wave
    q = g(0.24, 0.006, -110)                      # Q
    r = g(0.255, 0.008, 720)                      # R
    s = g(0.275, 0.008, -180)                     # S
    tw = g(0.45, 0.045, 220)                      # T wave
    return p + q + r + s + tw


def synthesize_ecg(seconds=12.0, fs=300, channels=3, hr=72, seed=0):
    """Return (samples, channels) float ADC counts of a clean multi-lead ECG."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    beat = _beat_template(fs)
    lead_gain = [1.0, -0.6, 1.3, 0.4, -0.9][:channels]
    sig = np.zeros((n, channels))
    rr = 60.0 / hr
    pos = int(0.2 * fs)
    while pos < n:
        jitter = int(rng.normal(0, 0.03 * fs))    # mild sinus arrhythmia
        i0 = pos + jitter
        i1 = min(n, i0 + beat.size)
        if i0 < 0:
            pos += int(rr * fs)
            continue
        seg = beat[: i1 - i0]
        for k in range(channels):
            sig[i0:i1, k] += seg * lead_gain[k]
        pos += int(rr * fs)
    sig += rng.normal(0, 6, sig.shape)            # baseline noise
    return sig


def _pack_ecg_dat(signal_counts, path, header_len=13, total_blocks=None):
    """Delta-encode + interleave + block-pack. Scales so all deltas fit int8."""
    n, ch = signal_counts.shape
    spb = (BLOCK_SIZE - header_len) // ch          # samples per channel per block
    usable = (n // spb) * spb
    sig = signal_counts[:usable].copy()
    # per-channel deltas (decoder does cumsum from 0, so delta[0]=sample[0])
    deltas = np.diff(sig, axis=0, prepend=0.0)
    m = np.max(np.abs(deltas))
    if m > 120:                                    # keep within int8 for clean roundtrip
        sig *= 120.0 / m
        deltas = np.diff(sig, axis=0, prepend=0.0)
    d = np.clip(np.round(deltas), -128, 127).astype(np.int8)
    inter = d.reshape(-1, ch).reshape(-1)          # already (samples, ch) -> interleaved
    nblocks = usable // spb
    if total_blocks is None:
        total_blocks = nblocks
    buf = bytearray(total_blocks * BLOCK_SIZE)
    counter = 5310
    for b in range(nblocks):
        off = b * BLOCK_SIZE
        buf[off] = 0x1d                            # tag
        buf[off + 1] = 0x00
        buf[off + 2:off + 5] = struct.pack("<I", counter)[:3]
        buf[off + 6] = 0x01
        buf[off + 8] = 0x02
        payload = inter[b * spb * ch:(b + 1) * spb * ch]
        buf[off + header_len:off + header_len + payload.size] = payload.tobytes()
        counter += 20
    open(path, "wb").write(buf)
    return nblocks, spb


def _write_prg(path, patient="SYNTHETIC PATIENT", serial="2019FCSYNTH01",
               start=datetime.datetime(2026, 1, 1, 12, 0, 0)):
    buf = bytearray(2048)
    # packed date @0x100
    struct.pack_into("<H", buf, 0x100, start.year)
    buf[0x102:0x107] = bytes([start.month, start.day, start.hour, start.minute, start.second])
    # software name @0x201 (length-prefixed)
    sw = b"CardioClip01"
    buf[0x200] = len(sw)
    buf[0x201:0x201 + len(sw)] = sw
    # patient name @0x243 (length-prefixed)
    nm = patient.encode("latin1", "ignore")[:38]
    buf[0x242] = len(nm)
    buf[0x243:0x243 + len(nm)] = nm
    # Delphi TDateTime doubles @0x2cf/0x2d7
    days = (start - DELPHI_EPOCH).total_seconds() / 86400.0
    struct.pack_into("<d", buf, 0x2cf, days)
    struct.pack_into("<d", buf, 0x2d7, days)
    # directory-ish + serial @0x610
    buf[0x400:0x40a] = b"CARDIOMERA"
    s = serial.encode()
    buf[0x610:0x610 + len(s)] = s
    open(path, "wb").write(buf)


def write_synthetic(out_dir=".", seconds=12.0, fs=300, channels=3, hr=72, seed=0):
    import os
    sig = synthesize_ecg(seconds, fs, channels, hr, seed)
    nblocks, spb = _pack_ecg_dat(sig, os.path.join(out_dir, "ECG.DAT"), total_blocks=None)
    _write_prg(os.path.join(out_dir, "FC1_PRG.DAT"))
    return {"blocks": nblocks, "samples_per_block": spb, "channels": channels, "fs": fs}


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    info = write_synthetic(out)
    print("wrote synthetic ECG.DAT + FC1_PRG.DAT:", info)
