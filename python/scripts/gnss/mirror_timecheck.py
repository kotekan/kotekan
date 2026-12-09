#!/usr/bin/env python3
"""Check the mirror stream's GPS times against the sky: where each GPS satellite's L2 CL code
sits in recorded MIRR records, against where its orbit puts it at the records' GPS times.

The mirror keeps each real code at its own time (it conjugates and reflects the spectrum, with
the carrier now at 1227.6 MHz less the Doppler), so CL, the dataless L2C pilot, can be found in
it. For each 3.2 ms block, the channels are joined back into one 41.2 MHz spectrum and
correlated with a CL replica generated at the block's GPS times: the satellite time is the GPS
time less the model range, troposphere and ionosphere over c, plus the satellite clock, all
taken from the obs log's rows of --chain at the site the broker uses. The correlation's peak,
summed in power over the blocks, gives the code's delay against the prediction (lags of 24 ns,
interpolated): 0 to tens of ns if the stream's times are right, the error itself otherwise. This
checks the stream's own samples, independent of the trackers' code phases and labels; it shares
only the broker's range model.

Joining the channels needs the band's shift (GnssMirrorBand get_clock, read live), so the
records must come from the current clock.

    mirror_timecheck.py DUMP [--obs-dir DIR] [--chain gps_l2c] [--rest URL] [--blocks N]

DUMP is MIRR records as mirror_sink.py --dump writes them.
"""

import argparse
import glob
import json
import os
import struct
import urllib.request

import numpy as np

C = 299792458.0
F_L2 = 1227.6e6
CHANNEL_HZ = 195312.5
PERIOD_NS = 5120
LO_HZ = 1225e6
BLOCK_S = 3.2e-3
CHIP_HZ = 1.023e6  # CM and CL chips alternate, CM first
CL_PERIOD_NS = 1_500_000_000
CL_LENGTH = 767250
L2C_FEEDBACK = 0o445112474
# IS-GPS-200 Table 3-II, CL initial states, PRN 1-32.
L2CL_INIT = [
    0o624145772, 0o506610362, 0o220360016, 0o710406104, 0o001143345, 0o053023326,
    0o652521276, 0o206124777, 0o015563374, 0o561522076, 0o023163525, 0o117776450,
    0o606516355, 0o003037343, 0o046515565, 0o671511621, 0o605402220, 0o002576207,
    0o525163451, 0o266527765, 0o006760703, 0o501474556, 0o743747443, 0o615534726,
    0o763621420, 0o720727474, 0o700521043, 0o222567263, 0o132765304, 0o746332245,
    0o102300466, 0o255231716,
]  # fmt: skip
MIRR_HEAD = struct.Struct("<IHHIqqiHHId")


def cl_code(prn):
    """PRN's CL code as +-1 (register LSB 0 -> +1), as gpsL2CCode.cpp generates it."""
    reg, out = L2CL_INIT[prn - 1], np.empty(CL_LENGTH, np.int8)
    for i in range(CL_LENGTH):
        out[i] = -1 if reg & 1 else 1
        reg = (reg >> 1) ^ (L2C_FEEDBACK if reg & 1 else 0)
    return out


def read_records(path):
    """[(GPS ns of the first sample, first freq_id, samples [chan][time])]."""
    out = []
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if len(h) < 4:
                break
            rec = f.read(struct.unpack("<I", h)[0])
            _, _, _, _, gpst_s, sample0, off, f0, n_chan, n_samp, _ = MIRR_HEAD.unpack_from(rec)
            scales = np.frombuffer(rec, "<f4", n_chan, MIRR_HEAD.size)
            cb = (n_samp + 1) // 2
            raw = np.frombuffer(rec, np.uint8, n_chan * cb, MIRR_HEAD.size + 4 * n_chan)
            nib = np.empty((n_chan, 2 * cb), np.uint8)
            nib[:, 0::2] = raw.reshape(n_chan, cb) & 15
            nib[:, 1::2] = raw.reshape(n_chan, cb) >> 4
            nib = nib[:, :n_samp]
            x = (2.0 * (nib & 3) - 3) + 1j * (2.0 * (nib >> 2 & 3) - 3)
            first = gpst_s * 10**9 + sample0 * PERIOD_NS + off
            out.append((first, f0, x * scales[:, None]))
    return out


def obs_rows(obs_dir, chain, t0_gps, t1_gps):
    """{prn: [(t GPS s, range m, range rate m/s, delays m, satellite clock s)]} in [t0, t1]."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(obs_dir, chain + "_*.jsonl")))[-2:]:
        size = os.path.getsize(path)
        with open(path) as f:
            f.seek(max(0, size - 64 * 1024 * 1024))
            f.readline()
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                t = r.get("t_gps")
                if t is None or not (t0_gps - 2 <= t <= t1_gps + 2):
                    continue
                if None in (r.get("range_m"), r.get("range_rate_mps"), r.get("sat_clk_s")):
                    continue
                d = (r.get("tropo_m") or 0.0) + (r.get("iono_m") or 0.0)
                rows.setdefault(r["prn"], []).append(
                    (t, r["range_m"], r["range_rate_mps"], d, r["sat_clk_s"])
                )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dump")
    ap.add_argument(
        "--obs-dir",
        default=os.environ.get("GNSS_OBS_DIR", "/home/lwlab/gnss/bladerf/obs"),
    )
    ap.add_argument("--chain", default="gps_l2c")
    ap.add_argument("--rest", default="http://localhost:12048")
    ap.add_argument("--band", default="mirror/band")
    ap.add_argument("--blocks", type=int, default=60, help="3.2 ms blocks to sum")
    a = ap.parse_args()

    with urllib.request.urlopen(a.rest + "/" + a.band + "/get_clock", timeout=5) as r:
        shift = float(json.load(r)["shift_samples"])
    recs = read_records(a.dump)
    m = round(BLOCK_S * CHANNEL_HZ)  # channel samples per block
    blocks = []  # (GPS ns of the block, spectrum over the band)
    for first, f0, x in recs:
        n_chan = x.shape[0]
        # Channel c's bins are mixed from its own centre at absolute time; joined into one
        # spectrum from the block's first sample they owe exp(i 2 pi k_c shift / N).
        n = round(122.88e6 * BLOCK_S)
        k_c = (f0 + np.arange(n_chan)) * m - round(LO_HZ / CHANNEL_HZ) * m
        turn = np.exp(2j * np.pi * k_c * shift / n)[:, None]
        for b in range(x.shape[1] // m):
            y = np.fft.fft(x[:, b * m : (b + 1) * m], axis=1) * turn
            # transform order -> -m/2 ... m/2 about each centre, channels in turn
            y = np.fft.fftshift(y, axes=1)
            blocks.append((first + b * m * PERIOD_NS, f0, y.reshape(-1)))
            if len(blocks) >= a.blocks:
                break
        if len(blocks) >= a.blocks:
            break
    f0 = blocks[0][1]
    u_n = blocks[0][2].size
    fs_band = u_n / BLOCK_S
    f_low = f0 * CHANNEL_HZ - (m // 2) * (CHANNEL_HZ / m)
    t0, t1 = blocks[0][0] * 1e-9, blocks[-1][0] * 1e-9
    rows = obs_rows(a.obs_dir, a.chain, t0, t1)
    print(
        "%d blocks from %d records, %.3f s; shift %.3f samples; %d satellites with rows"
        % (len(blocks), len(recs), t1 - t0 + BLOCK_S, shift, len(rows))
    )
    u = np.arange(u_n)
    for prn in sorted(p for p in rows if 1 <= p <= 32):
        code = cl_code(prn)
        rr = rows[prn]
        power = np.zeros(u_n)
        for t_ns, _, z in blocks:
            t_mid = t_ns * 1e-9
            row = min(rr, key=lambda q: abs(q[0] - t_mid))
            tr, rng, rate, dly, clk = row
            # Satellite time at the block's samples, from an integer ns base: as an absolute
            # double, a GPS time resolves only ~0.2 us.
            dt = u / fs_band
            off = (t_ns - round(tr * 1e9)) * 1e-9 + dt
            t_sv_rel = dt - (rng + rate * off + dly) / C + clk
            phase = ((t_ns % CL_PERIOD_NS) * 1e-9 + t_sv_rel) % 1.5
            slot = np.floor(phase * CHIP_HZ).astype(np.int64)
            rep = np.where(slot % 2 == 1, code[(slot // 2) % CL_LENGTH], 0).astype(float)
            dop = -rate / C * F_L2
            rep = rep * np.exp(2j * np.pi * (F_L2 - dop - f_low) * dt)
            lag = np.fft.ifft(z * np.conj(np.fft.fft(rep)))
            power += np.abs(lag) ** 2
        k = int(np.argmax(power))
        # A parabola through the peak and its neighbours places it between lags.
        y0, y1, y2 = power[k - 1], power[k], power[(k + 1) % u_n]
        frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if y0 - 2 * y1 + y2 < 0 else 0.0
        d = ((k if k < u_n // 2 else k - u_n) + frac) / fs_band
        snr = power[k] / np.median(power)
        print(
            "PRN %2d  peak %+9.1f ns  (%+.4f ms)  peak/median %.0f"
            % (prn, d * 1e9, d * 1e3, snr)
        )


if __name__ == "__main__":
    main()
