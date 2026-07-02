#!/usr/bin/env python3
"""
Rough ectopic-burden estimate for a CardioMera Holter recording.

*** NOT A DIAGNOSIS. ***  This classifies beats by RHYTHM only (R-R prematurity
plus a compensatory pause), NOT by QRS MORPHOLOGY. Real classification of
ventricular vs supraventricular ectopy vs artifact requires beat-shape analysis
and a clinician / certified Holter software. Use this only to get a sense of the
order of magnitude.

Note: the ectopic percentage is derived from R-R timing with a self-scaling
detection threshold, so it is invariant to the ADC gain -- microvolt calibration
does not change these numbers.

Pipeline:
  1. Reconstruct one channel in chunks with a continuous cumulative sum.
  2. Band-pass 5-25 Hz (QRS enhancement; removes drift/respiration/noise).
  3. R-peak detection: adaptive threshold + 250 ms refractory + T-wave rejection.
  4. Per-beat classification against the local R-R (premature + compensatory pause).
  5. Percentages + per-hour breakdown.
"""
import argparse
import datetime
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

BLOCK_SIZE = 1024

# rhythm-classification thresholds
PREMATURE    = 0.80   # RR shorter than 80% of local median = premature
COMPENSATORY = 1.15   # next RR longer than 115% = compensatory pause
PAUSE_S      = 2.0    # RR > 2 s = significant pause
TWAVE_WIN    = 0.36   # T-wave rejection window, seconds
TWAVE_RATIO  = 0.55   # a peak below 55% of the previous one within the window = likely T


def bandpass(x, fs, lo=5, hi=25):
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], "band")
    return filtfilt(b, a, x)


def detect_all(path, fs, channels, header_len, detect_channel):
    mm = np.fromfile(path, dtype=np.uint8).reshape(-1, BLOCK_SIZE)
    nz = np.where(mm.any(axis=1))[0]
    nblk = int(nz.max()) + 1 if nz.size else 0
    spb = (BLOCK_SIZE - header_len) // channels
    payload = (mm[:nblk, header_len:header_len + spb * channels]
               .reshape(-1, channels)[:, detect_channel].astype(np.int8).astype(np.int32))
    total = payload.size

    CHUNK, OVER = 300_000, 3_000
    acc, pos = 0, 0
    peaks, amps = [], []
    while pos < total:
        a, b = max(0, pos - OVER), min(total, pos + CHUNK)
        base = acc - int(payload[a:pos].sum()) if pos > a else acc
        sig = np.cumsum(payload[a:b]) + base
        f = bandpass(sig.astype(float), fs)
        thr = max(4.0 * np.median(np.abs(f)) / 0.6745, 1.0)
        pk, props = find_peaks(f, height=thr, distance=int(0.25 * fs))
        gpk = pk + a
        keep = gpk >= pos
        peaks.extend(gpk[keep].tolist())
        amps.extend(props["peak_heights"][keep].tolist())
        acc += int(payload[pos:b].sum())
        pos = b
    peaks, amps = np.array(peaks), np.array(amps)
    order = np.argsort(peaks)
    peaks, amps = peaks[order], amps[order]

    keep = np.ones(peaks.size, bool)              # T-wave rejection
    for i in range(1, peaks.size):
        if (peaks[i] - peaks[i - 1]) / fs < TWAVE_WIN and amps[i] < TWAVE_RATIO * amps[i - 1]:
            keep[i] = False
    return peaks[keep], amps[keep], total


def classify(peaks, fs):
    rr = np.diff(peaks) / fs
    n = peaks.size
    med = np.empty(rr.size)
    for i in range(rr.size):
        lo, hi = max(0, i - 8), min(rr.size, i + 9)
        med[i] = np.median(rr[lo:hi])
    premature = np.zeros(n, bool)
    pause = np.zeros(n, bool)
    for i in range(1, rr.size):
        if rr[i - 1] < PREMATURE * med[i - 1] and rr[i] > COMPENSATORY * med[i]:
            premature[i] = True
    pause[1:] = rr > PAUSE_S
    return rr, premature, pause


def signal_quality_mask(peaks, rr, fs):
    """Flag ~10 s windows as unreliable (noise)."""
    WIN = 10 * fs
    good = np.ones(rr.size, bool)
    for e in np.arange(0, peaks[-1] + WIN, WIN):
        m = (peaks[:-1] >= e) & (peaks[:-1] < e + WIN)
        if m.sum() < 3:
            good[m] = False
            continue
        seg = rr[m]
        cov = np.std(seg) / (np.mean(seg) + 1e-9)
        if cov > 0.55 or np.mean(seg < 0.33) > 0.30 or np.median(60 / seg) > 150:
            good[m] = False
    return good


def _resolve_start(args):
    if args.start:
        return datetime.datetime.fromisoformat(args.start)
    try:                                          # read from FC1_PRG.DAT if present
        import meditech_decode
        s = meditech_decode.parse_prg(args.prg).get("recording_start")
        if s:
            return s
    except Exception:
        pass
    return datetime.datetime(1970, 1, 1)


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Rough rhythm-based ectopic-burden estimate "
                                            "for a CardioMera Holter recording (NOT a diagnosis).")
    p.add_argument("ecg", nargs="?", default="ECG.DAT")
    p.add_argument("--prg", default="FC1_PRG.DAT", help="config file for the start timestamp")
    p.add_argument("--start", default=None, help="override start time (ISO 8601)")
    p.add_argument("--channels", type=int, default=3)
    p.add_argument("--rate", type=int, default=300)
    p.add_argument("--header-len", type=int, default=13)
    p.add_argument("--detect-channel", type=int, default=2, help="channel index for R detection")
    p.add_argument("--events-out", default="arrhythmia_events.npz")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    start = _resolve_start(a)
    print("== Ectopic-burden estimate (rhythm-based; NOT a diagnosis) ==")
    peaks, amps, nsamp = detect_all(a.ecg, a.rate, a.channels, a.header_len, a.detect_channel)
    dur_h = nsamp / a.rate / 3600
    rr, premature, pause = classify(peaks, a.rate)
    good = signal_quality_mask(peaks, rr, a.rate)
    total = peaks.size
    hr = 60 / rr
    npre_all = int(premature.sum())
    npre_clean = int((premature[:-1] & good).sum())
    nbeat_clean = int(good.sum())

    print(f"Length: {dur_h:.2f} h,  total beats: {total:,}")
    print(f"Median HR: {np.median(hr):.0f} bpm  (p2 {np.percentile(hr,2):.0f}, "
          f"p98 {np.percentile(hr,98):.0f})")
    print(f"Premature beats (all): {npre_all:,} = {100*npre_all/max(total,1):.2f}% of beats")
    print(f"Premature beats (quality-gated): {npre_clean:,} = "
          f"{100*npre_clean/max(nbeat_clean,1):.2f}%")
    print(f"Excluded as noise/unreliable: {100*(1-good.mean()):.1f}% of intervals")
    print(f"Pauses > {PAUSE_S:.0f} s: {int(pause.sum())}")

    hours = (peaks / a.rate / 3600).astype(int)
    print("\nPer-hour burden (recording hour : beats : ectopics : %):")
    for hh in range(int(dur_h) + 1):
        m = hours == hh
        tb = int(m.sum())
        if tb == 0:
            continue
        eb = int(premature[m].sum())
        ts = (start + datetime.timedelta(hours=hh)).strftime("%m-%d %H:%M")
        bar = "#" * min(40, int(60 * eb / max(tb, 1)))
        print(f"  h{hh:2d} [{ts}]: {tb:5d} : {eb:4d} : {100*eb/tb:5.2f}% {bar}")

    np.savez(a.events_out, peaks=peaks, premature=premature, pause=pause,
             good=np.append(good, False), fs=a.rate)
    print(f"\nEvents saved: {a.events_out}")


if __name__ == "__main__":
    main()
