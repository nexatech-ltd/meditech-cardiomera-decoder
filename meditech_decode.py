#!/usr/bin/env python3
"""
Decoder for Meditech CardioMera (FC1) Holter ECG recordings.

Reads the two files a CardioMera writes to its SD card -- ECG.DAT and
FC1_PRG.DAT -- reconstructs the multi-channel ECG and exports EDF+.

The on-card byte format is proprietary and undocumented; it was reverse
engineered from a real recording (see README.md). The physical acquisition
parameters below are confirmed by the manufacturer's device manual.

ECG.DAT
  - Fixed-size container: N blocks of 1024 bytes. Any all-zero tail is a
    pre-allocated but unwritten buffer (the recorder sizes the file up front
    and stops writing when it powers off).
  - Each block: 13-byte header + 1011 data bytes (= 3 channels x 337 samples).
        byte 0      : block tag (0x1d / 0x19 / 0x0d) -- flags/type, does NOT
                      change the data layout (data always starts at byte 13)
        byte 1      : 0x00
        bytes 2..4  : 24-bit LE counter (+20 per block; a device clock/index)
        bytes 5..12 : housekeeping fields (typically constant: 01 02 ..)
        bytes 13..1023 : channels of int8 DELTAS, interleaved c0,c1,c2,c0,...
  - Signal = per-channel cumulative sum of the deltas.

FC1_PRG.DAT (2 KB)
  - Programming/configuration file: patient name & ID, device serial,
    software name, timestamps (Delphi TDateTime doubles).

Acquisition parameters (confirmed by the Meditech device manual):
    channels        = up to 3 bipolar   (default here: 3)
    storage rate    = 150 / 300 / 600 Hz  (default here: 300 Hz)
    ADC resolution  = 12 bit
    ADC sensitivity = 4 uV per count  (16 mV peak-to-valley / 4096)

The channel count / storage rate for a given recording are selectable on the
device and are (almost certainly) encoded in FC1_PRG.DAT, but that field is not
yet decoded -- override via CLI flags if your recording differs.
"""
import struct
import argparse
import datetime
import numpy as np

# -- Format defaults (CardioMera FC1) ----------------------------------------
BLOCK_SIZE          = 1024
DEFAULT_HEADER_LEN  = 13            # data starts here in every block
DEFAULT_CHANNELS    = 3
DEFAULT_RATE        = 300           # Hz (storage rate)
DEFAULT_GAIN_UV     = 4.0           # microvolts per ADC count (manufacturer spec)
DELPHI_EPOCH        = datetime.datetime(1899, 12, 30)


def samples_per_block(channels=DEFAULT_CHANNELS, header_len=DEFAULT_HEADER_LEN):
    return (BLOCK_SIZE - header_len) // channels


# -- Patient / device metadata from FC1_PRG.DAT ------------------------------
def _lpstr(raw, off, maxlen=40):
    """Read a length-prefixed printable ASCII string at `off` (length byte first)."""
    if not (0 <= off < len(raw)):
        return None
    n = raw[off]
    if not (1 <= n <= maxlen) or off + 1 + n > len(raw):
        return None
    s = raw[off + 1:off + 1 + n]
    if not all(32 <= c < 127 for c in s):
        return None
    return s.decode("latin1").strip()


def parse_prg(path="FC1_PRG.DAT"):
    raw = open(path, "rb").read()
    meta = {}
    i = raw.find(b"2019FC")                       # device serial
    if i >= 0:
        meta["device_serial"] = raw[i:i + 13].decode("latin1", "ignore")
    name = _lpstr(raw, 0x242)                     # length-prefixed patient name @0x242
    if name:
        meta["patient"] = name
    pid = _lpstr(raw, 0x2ae)                       # length-prefixed patient ID @0x2ae
    if pid:
        meta["patient_id"] = pid
    stamps = []
    for off in range(len(raw) - 8):               # Delphi TDateTime doubles
        v = struct.unpack_from("<d", raw, off)[0]
        if 40000 < v < 50000:
            stamps.append(DELPHI_EPOCH + datetime.timedelta(days=v))
    if stamps:
        meta["timestamps"] = sorted(set(stamps))
        meta["recording_start"] = min(stamps)
    return meta


# -- Recorded region + integrity report --------------------------------------
def analyze_integrity(path="ECG.DAT", channels=DEFAULT_CHANNELS, rate=DEFAULT_RATE,
                      header_len=DEFAULT_HEADER_LEN):
    raw = np.fromfile(path, dtype=np.uint8)
    nblk = raw.size // BLOCK_SIZE
    blocks = raw[:nblk * BLOCK_SIZE].reshape(nblk, BLOCK_SIZE)
    nonzero = np.where(blocks.any(axis=1))[0]
    recorded = int(nonzero.max()) + 1 if nonzero.size else 0
    tag = blocks[:recorded, 0]
    spb = samples_per_block(channels, header_len)
    return {
        "total_blocks": nblk,
        "recorded_blocks": recorded,
        "unused_blocks": nblk - recorded,
        "bad_tag_blocks": int(np.count_nonzero(~np.isin(tag, [0x1d, 0x19, 0x0d]))),
        "zero_blocks_inside": int(np.count_nonzero(~blocks[:recorded].any(axis=1))),
        "recorded_seconds": recorded * spb / rate,
    }


# -- Lossless reconstruction: deltas -> integrated signal (ADC counts) --------
def reconstruct(path="ECG.DAT", channels=DEFAULT_CHANNELS, header_len=DEFAULT_HEADER_LEN,
                n_blocks=None):
    """Return an int32 array (samples, channels): integrated signal in ADC counts."""
    raw = np.fromfile(path, dtype=np.uint8)
    nblk = raw.size // BLOCK_SIZE
    blocks = raw[:nblk * BLOCK_SIZE].reshape(nblk, BLOCK_SIZE)
    if n_blocks is None:
        nonzero = np.where(blocks.any(axis=1))[0]
        n_blocks = int(nonzero.max()) + 1 if nonzero.size else 0
    spb = samples_per_block(channels, header_len)
    payload = blocks[:n_blocks, header_len:header_len + spb * channels]
    deltas = payload.reshape(-1, channels).astype(np.int8).astype(np.int32)
    return np.cumsum(deltas, axis=0)


# -----------------------------------------------------------------------------
#  Baseline-drift handling for EDF export (see README "Sample encoding").
#  A plain cumsum is exact but drifts past int16; remove the slow component with
#  one of these standard ECG high-passes. Returns counts with drift removed.
# -----------------------------------------------------------------------------
def correct_baseline(signal, fs=DEFAULT_RATE, method="leaky"):
    from scipy.signal import lfilter, butter, filtfilt
    if method == "leaky":                         # (A) leaky integrator / DC block
        alpha = 0.999
        deltas = np.diff(signal, axis=0, prepend=signal[:1])
        return lfilter([1.0], [1.0, -alpha], deltas, axis=0)
    if method == "butter":                        # (B) 0.05 Hz Butterworth high-pass
        b, a = butter(2, 0.05 / (fs / 2), "high")
        return filtfilt(b, a, signal.astype(float), axis=0)
    if method == "movavg":                        # (C) subtract long moving average
        w = int(2.0 * fs) | 1
        k = np.ones(w) / w
        base = np.stack([np.convolve(signal[:, c], k, "same") for c in range(signal.shape[1])], 1)
        return signal - base
    raise ValueError(f"unknown baseline method: {method}")


# -- EDF+ export --------------------------------------------------------------
def export_edf(signal, meta, out_path="cardiomera.edf", rate=DEFAULT_RATE,
               gain_uv=DEFAULT_GAIN_UV, channel_names=None):
    """Write EDF+ in microvolts (physical = ADC counts * gain_uv)."""
    import pyedflib
    n_ch = signal.shape[1]
    names = channel_names or [f"CH{k+1}" for k in range(n_ch)]
    edf = pyedflib.EdfWriter(out_path, n_ch, file_type=pyedflib.FILETYPE_EDFPLUS)
    if meta.get("recording_start"):
        edf.setStartdatetime(meta["recording_start"])
    name = "".join(c if 32 < ord(c) < 127 else "_" for c in meta.get("patient", "UNKNOWN"))
    edf.setPatientName(name.replace(" ", "_") or "UNKNOWN")
    signal_uv = signal * gain_uv
    headers = []
    for k in range(n_ch):
        ch = signal_uv[:, k]
        pmin, pmax = int(np.floor(ch.min())), int(np.ceil(ch.max()))
        if pmin == pmax:
            pmax = pmin + 1
        headers.append({
            "label": names[k], "dimension": "uV", "sample_frequency": rate,
            "physical_min": pmin, "physical_max": pmax,
            "digital_min": -32768, "digital_max": 32767,
            "transducer": "", "prefilter": "DC-block 0.05Hz",
        })
    edf.setSignalHeaders(headers)
    edf.writeSamples([signal_uv[:, k].astype(np.float64) for k in range(n_ch)])
    edf.close()
    return out_path


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Decode a Meditech CardioMera (FC1) Holter "
                                            "recording to EDF+.")
    p.add_argument("ecg", nargs="?", default="ECG.DAT", help="raw ECG.DAT (default: ECG.DAT)")
    p.add_argument("prg", nargs="?", default="FC1_PRG.DAT",
                   help="config FC1_PRG.DAT (default: FC1_PRG.DAT)")
    p.add_argument("-o", "--out", default="cardiomera.edf", help="output EDF path")
    p.add_argument("--channels", type=int, default=DEFAULT_CHANNELS)
    p.add_argument("--rate", type=int, default=DEFAULT_RATE, help="storage rate in Hz")
    p.add_argument("--gain", type=float, default=DEFAULT_GAIN_UV, help="microvolts per ADC count")
    p.add_argument("--header-len", type=int, default=DEFAULT_HEADER_LEN)
    p.add_argument("--baseline", choices=["leaky", "butter", "movavg"], default="leaky")
    p.add_argument("--report-only", action="store_true",
                   help="print metadata + integrity report and exit (no EDF)")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    print("== Meditech CardioMera decoder ==")
    meta = parse_prg(a.prg)
    print("Patient :", meta.get("patient"))
    print("Device  :", meta.get("device_serial"))
    print("Start   :", meta.get("recording_start"))
    integ = analyze_integrity(a.ecg, a.channels, a.rate, a.header_len)
    print(f"Blocks total: {integ['total_blocks']}, recorded: {integ['recorded_blocks']}, "
          f"unused: {integ['unused_blocks']}")
    print(f"Corrupt blocks inside recording: tag={integ['bad_tag_blocks']}, "
          f"zero={integ['zero_blocks_inside']}")
    print(f"Recording length: {integ['recorded_seconds']/3600:.2f} h "
          f"({a.channels} ch @ {a.rate} Hz)")
    if a.report_only:
        return
    print("Reconstructing signal...")
    sig = reconstruct(a.ecg, a.channels, a.header_len)
    print("  raw cumsum shape:", sig.shape)
    sig = correct_baseline(sig, a.rate, a.baseline)
    print(f"Exporting EDF ({a.baseline} baseline, {a.gain} uV/count)...")
    print("Done:", export_edf(sig, meta, a.out, a.rate, a.gain))


if __name__ == "__main__":
    main()
