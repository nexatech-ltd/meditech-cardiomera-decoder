#!/usr/bin/env python3
"""
Decoder for Meditech CardioMera (FC1) Holter ECG recordings.

Reads the two files a CardioMera writes to its SD card -- ECG.DAT and
FC1_PRG.DAT -- reconstructs the 3-channel ECG and exports EDF+.

The on-card byte format is proprietary and undocumented; it was reverse
engineered from a real recording (see README.md and FORMAT.md). The physical
acquisition parameters below are confirmed by the manufacturer's device manual.

ECG.DAT
  - Fixed-size container: N blocks of 1024 bytes. Any all-zero tail is a
    pre-allocated but unwritten buffer (the recorder sizes the file up front
    and stops writing when it powers off).
  - Each block: 13-byte header + 1011 data bytes (= 3 channels x 337 samples).
        byte 0      : block tag (0x1d / 0x19 / 0x0d) -- flags/type, does NOT
                      change the data layout (data always starts at byte 13)
        byte 1      : 0x00
        bytes 2..4  : 24-bit LE counter (+20 per block; a device clock/index,
                      NOT a sample count)
        bytes 5..12 : housekeeping fields (typically constant: 01 02 ..)
        bytes 13..1023 : 3 channels of int8 DELTAS, interleaved c0,c1,c2,c0,...
  - Signal = per-channel cumulative sum of the deltas.

FC1_PRG.DAT (2 KB)
  - Programming/configuration file: patient name & ID, device serial,
    software name, timestamps (Delphi TDateTime doubles).

Parameters (confirmed by the Meditech device manual; see README citations):
    channels        = up to 3 bipolar   (this recording: 3)
    storage rate    = 150 / 300 / 600 Hz  (this recording: 300 Hz, from physiology)
    ADC resolution  = 12 bit
    ADC sensitivity = 4 uV per count  (16 mV peak-to-valley / 4096)
"""
import struct
import datetime
import numpy as np

# -- Verified format constants -----------------------------------------------
BLOCK_SIZE        = 1024
HEADER_LEN        = 13            # data starts at byte 13 in EVERY block
N_CHANNELS        = 3
SAMPLES_PER_BLOCK = (BLOCK_SIZE - HEADER_LEN) // N_CHANNELS   # 337
SAMPLE_RATE       = 300           # Hz (storage rate)
ADC_GAIN_UV       = 4.0           # microvolts per ADC count (manufacturer spec)
CHANNEL_NAMES     = ["CH1", "CH2", "CH3"]
DELPHI_EPOCH      = datetime.datetime(1899, 12, 30)


# -- Patient / device metadata from FC1_PRG.DAT ------------------------------
def parse_prg(path="FC1_PRG.DAT"):
    raw = open(path, "rb").read()
    meta = {}
    i = raw.find(b"2019FC")                       # device serial (e.g. 2019FCxxxxxxx)
    if i >= 0:
        meta["device_serial"] = raw[i:i + 13].decode("latin1", "ignore")
    i = raw.find(b"\x0d", 0x240)                  # length-prefixed patient name @ ~0x243
    if i >= 0:
        meta["patient"] = raw[i + 1:i + 40].split(b"\x00")[0].decode("latin1", "ignore").strip()
    stamps = []
    for off in range(len(raw) - 8):               # Delphi TDateTime doubles
        v = struct.unpack_from("<d", raw, off)[0]
        if 40000 < v < 50000:                     # plausible date range ~1909..2036
            stamps.append(DELPHI_EPOCH + datetime.timedelta(days=v))
    if stamps:
        meta["timestamps"] = sorted(set(stamps))
        meta["recording_start"] = min(stamps)
    return meta


# -- Recorded region + integrity report --------------------------------------
def analyze_integrity(path="ECG.DAT"):
    raw = np.fromfile(path, dtype=np.uint8)
    nblk = raw.size // BLOCK_SIZE
    blocks = raw[:nblk * BLOCK_SIZE].reshape(nblk, BLOCK_SIZE)
    nonzero = np.where(blocks.any(axis=1))[0]
    recorded = int(nonzero.max()) + 1 if nonzero.size else 0
    tag = blocks[:recorded, 0]
    return {
        "total_blocks": nblk,
        "recorded_blocks": recorded,
        "unused_blocks": nblk - recorded,
        "bad_tag_blocks": int(np.count_nonzero(~np.isin(tag, [0x1d, 0x19, 0x0d]))),
        "zero_blocks_inside": int(np.count_nonzero(~blocks[:recorded].any(axis=1))),
        "recorded_seconds": recorded * SAMPLES_PER_BLOCK / SAMPLE_RATE,
    }


# -- Lossless reconstruction: deltas -> integrated signal (ADC counts) --------
def reconstruct(path="ECG.DAT", n_blocks=None):
    """Return an int32 array of shape (samples, 3): the integrated signal in raw
    ADC counts (global cumulative sum of the stored deltas)."""
    raw = np.fromfile(path, dtype=np.uint8)
    nblk = raw.size // BLOCK_SIZE
    blocks = raw[:nblk * BLOCK_SIZE].reshape(nblk, BLOCK_SIZE)
    if n_blocks is None:
        nonzero = np.where(blocks.any(axis=1))[0]
        n_blocks = int(nonzero.max()) + 1
    payload = blocks[:n_blocks, HEADER_LEN:HEADER_LEN + SAMPLES_PER_BLOCK * N_CHANNELS]
    deltas = payload.reshape(-1, N_CHANNELS).astype(np.int8).astype(np.int32)
    return np.cumsum(deltas, axis=0)


# -----------------------------------------------------------------------------
#  Baseline-drift handling for EDF export.
#
#  A plain cumulative sum of the deltas is mathematically exact but accumulates
#  a tiny DC bias (~+36 counts/block), so over a multi-day record it runs into
#  the millions and no longer fits the int16 that EDF requires. The ECG content
#  (QRS, rhythm, morphology) lives in the AC component and is fully preserved;
#  only the slow drift must be removed. This is a standard ECG step. Choose one:
#
#    (A) Leaky integrator (DC block):  y[n] = alpha*y[n-1] + delta[n]
#        alpha ~= 0.999 -> ~0.05 Hz corner at 300 Hz. Simple, fast (lfilter).
#    (B) Butterworth high-pass on the finished cumsum (0.05 Hz) -- clinical
#        standard, best ST/T-segment fidelity.
#    (C) Subtract a long moving average (~2-3 s window) -- crude, no IIR.
#
#  Input `signal` is (samples, 3) int32 raw cumsum; return (samples, 3) with the
#  drift removed, still in ADC-count units (µV scaling happens at export time).
#  Default below is (A).
# -----------------------------------------------------------------------------
def correct_baseline(signal, fs=SAMPLE_RATE):
    from scipy.signal import lfilter
    alpha = 0.999
    deltas = np.diff(signal, axis=0, prepend=signal[:1])
    return lfilter([1.0], [1.0, -alpha], deltas, axis=0)


# -- EDF+ export --------------------------------------------------------------
def export_edf(signal, meta, out_path="cardiomera.edf", gain_uv=ADC_GAIN_UV):
    """Write EDF+ in microvolts (physical = ADC counts * gain_uv)."""
    import pyedflib
    edf = pyedflib.EdfWriter(out_path, N_CHANNELS, file_type=pyedflib.FILETYPE_EDFPLUS)
    if meta.get("recording_start"):
        edf.setStartdatetime(meta["recording_start"])
    name = "".join(c if 32 < ord(c) < 127 else "_" for c in meta.get("patient", "UNKNOWN"))
    edf.setPatientName(name.replace(" ", "_") or "UNKNOWN")
    signal_uv = signal * gain_uv
    headers = []
    for k in range(N_CHANNELS):
        ch = signal_uv[:, k]
        pmin, pmax = int(np.floor(ch.min())), int(np.ceil(ch.max()))
        if pmin == pmax:
            pmax = pmin + 1
        headers.append({
            "label": CHANNEL_NAMES[k], "dimension": "uV",
            "sample_frequency": SAMPLE_RATE,
            "physical_min": pmin, "physical_max": pmax,
            "digital_min": -32768, "digital_max": 32767,
            "transducer": "", "prefilter": "DC-block 0.05Hz",
        })
    edf.setSignalHeaders(headers)
    edf.writeSamples([signal_uv[:, k].astype(np.float64) for k in range(N_CHANNELS)])
    edf.close()
    return out_path


def main():
    print("== Meditech CardioMera decoder ==")
    meta = parse_prg()
    print("Patient :", meta.get("patient"))
    print("Device  :", meta.get("device_serial"))
    print("Start   :", meta.get("recording_start"))
    integ = analyze_integrity()
    print(f"Blocks total: {integ['total_blocks']}, recorded: {integ['recorded_blocks']}, "
          f"unused: {integ['unused_blocks']}")
    print(f"Corrupt blocks inside recording: tag={integ['bad_tag_blocks']}, "
          f"zero={integ['zero_blocks_inside']}")
    print(f"Recording length: {integ['recorded_seconds']/3600:.2f} h")
    print("Reconstructing signal...")
    sig = reconstruct()
    print("  raw cumsum shape:", sig.shape)
    sig = correct_baseline(sig)
    print("Exporting EDF...")
    print("Done:", export_edf(sig, meta))


if __name__ == "__main__":
    main()
