"""Real lane-dump channels and the offline reference for test_gnss_lane_inchannel.

From one frame of a GnssN2Project lane dump and the node config it ran with, per channel: the raw
block R, a noise model N on the node model's entries (the autos and noise_model_pairs, from the
offline per-frame fit refine_test.fit), the lanes the node projected, the steering vector of
Tau A at the frame time (geometry only, as the node builds it without the instrumental phase
table), and the results of the offline code on Rs = R - N: the gate z (taua_gate.py),
xpol_test.xlanes at the anchor, and the projector of refine_test.orth of the lanes with and
without taua_gate.protect, applied to two probe vectors. Version 2 adds the successive step
(lane_inchannel_successive; defl_test2.py sz8a3): the gated lanes strongest first, each on the
block projected off the X and Y halves of those measured before it, with the same projector
probes. Version 3 adds the whole-vector deflation variants (lane_inchannel_native_deflate,
lane_inchannel_full_deflate; defl_test6.py): natives out as full vectors first, measured lanes out as
full vectors, and both.

    make_fixture.py CONFIG DUMP OUT.bin [FREQ_ID ...]     (no FREQ_ID: every channel)
"""

import struct
import sys

import numpy as np
import yaml

sys.path.insert(0, "/home/kvand/gnss/fixtures/lane_refine_1203")
sys.path.insert(0, "/home/kvand/gnss/fixtures/gw1268_xfer_1202")
sys.path.insert(0, "/home/kvand/gnss/fixtures/hi21_feasibility")
import hi21_lib as L  # noqa: E402
import ld_read  # noqa: E402
import refine_test as RT  # noqa: E402
import taua_gate as TG  # noqa: E402
import xpol_test as XP  # noqa: E402

Z_MIN, ANCHOR = 8.0, 3.0  # taua_gate.py z8a3
SIGN = 1.0  # elem_steer_sign
CH_HZ = 195312.5


def gs_add(rows, h):
    """Append h to the orthonormal rows after taking it off them (dropped if < 1e-24 is left)."""
    h = h.copy()
    for q in rows:
        h -= q * np.vdot(q, h)
    e = np.vdot(h, h).real
    if e > 1e-24:
        rows.append(h / np.sqrt(e))


def successive_full(Rs, V0, mu, isx, z, gate, xfer, native_full, step_full):
    """successive() with P = P_h P_f: P_f off full vectors (the non-transfer lanes first with
    native_full; each measured lane with step_full), P_h off the measured lanes' X and Y halves
    otherwise; xpol_test.xlanes on P Rs P^H."""
    n = len(isx)
    Xi, Yi = np.nonzero(isx)[0], np.nonzero(~isx)[0]
    full, rows = [], {"X": [], "Y": []}
    if native_full:
        for j in range(V0.shape[1]):
            if xfer[j] != 1:
                gs_add(full, V0[:, j])
    V = V0.copy()
    upd = np.zeros(V0.shape[1], bool)
    for j in sorted(np.nonzero(gate)[0], key=lambda i: -z[i]):
        Pf = np.eye(n, dtype=complex)
        for q in full:
            Pf -= np.outer(q, q.conj())
        Ph = np.eye(n, dtype=complex)
        for half, idx in (("X", Xi), ("Y", Yi)):
            for q in rows[half]:
                Ph[np.ix_(idx, idx)] -= np.outer(q, q.conj())
        P = Ph @ Pf
        p = P @ V0[:, j]
        if np.linalg.norm(p[Xi]) < 1e-3 or np.linalg.norm(p[Yi]) < 1e-3:
            continue
        p = p / np.linalg.norm(p)
        Vj = V0.copy()
        Vj[:, j] = p
        sel = np.zeros(V0.shape[1], bool)
        sel[j] = True
        V[:, j] = XP.xlanes(P @ Rs @ P.conj().T, Vj, mu, isx, sel)[:, j]
        upd[j] = True
        if step_full:
            gs_add(full, V[:, j])
        else:
            gs_add(rows["X"], V[Xi, j])
            gs_add(rows["Y"], V[Yi, j])
    return V, upd


FULL_MODES = ((True, False), (False, True), (True, True))  # (native_full, step_full)


def successive(Rs, V0, mu, isx, z, gate):
    """The gated lanes measured strongest first, each from its pointer projected off the X and Y
    halves of the lanes measured before it (renormalised), with xpol_test.xlanes on P Rs P, P the
    block-diagonal projector off those halves; a lane whose deflated X or Y half has norm < 1e-3
    keeps its pointer. Returns the lanes and the mask of those that changed."""
    n = len(isx)
    Xi, Yi = np.nonzero(isx)[0], np.nonzero(~isx)[0]
    rows = {"X": [], "Y": []}
    V = V0.copy()
    upd = np.zeros(V0.shape[1], bool)

    def proj(half):
        idx = Xi if half == "X" else Yi
        P = np.eye(len(idx), dtype=complex)
        for q in rows[half]:
            P -= np.outer(q, q.conj())
        return idx, P

    for j in sorted(np.nonzero(gate)[0], key=lambda i: -z[i]):
        (xi_, PX), (yi_, PY) = proj("X"), proj("Y")
        P = np.zeros((n, n), complex)
        P[np.ix_(xi_, xi_)], P[np.ix_(yi_, yi_)] = PX, PY
        p = P @ V0[:, j]
        if np.linalg.norm(p[Xi]) < 1e-3 or np.linalg.norm(p[Yi]) < 1e-3:
            continue
        p = p / np.linalg.norm(p)
        Vj = V0.copy()
        Vj[:, j] = p
        sel = np.zeros(V0.shape[1], bool)
        sel[j] = True
        V[:, j] = XP.xlanes(P @ Rs @ P, Vj, mu, isx, sel)[:, j]
        upd[j] = True
        for half, idx in (("X", Xi), ("Y", Yi)):
            h = V[idx, j].copy()
            for q in rows[half]:
                h -= q * np.vdot(q, h)
            e = np.vdot(h, h).real
            if e > 1e-24:
                rows[half].append(h / np.sqrt(e))
    return V, upd


def main():
    cfg = yaml.safe_load(open(sys.argv[1]))
    path, out = sys.argv[2], sys.argv[3]
    want = set(int(x) for x in sys.argv[4:])
    g = 0 if "_gnss0_" in path else 1
    blk = [
        b
        for b in RT.proj_blocks(cfg)
        if str(b.get("board_group", "")).endswith("gnss%d" % g)
    ][0]
    G, isx = RT.Geo(blk), XP.isx_of(blk)
    n = G.n
    st = list(blk["stations"])
    ts = list(blk["tracker_stations"])
    e2a = np.array([st.index(s) if s in st else -1 for s in ts], np.int32)
    pos = np.array(blk["elem_positions_enu"], float).reshape(-1, 3)
    pairs = np.array(
        sorted(
            tuple(sorted((st.index(a), st.index(b))))
            for a, b in blk["noise_model_pairs"]
        ),
        np.int32,
    )
    assert set(map(tuple, pairs)) == set((i, j) for i, j in zip(G.si, G.sj) if i < j)
    fr = next(ld_read.frames(path))
    assert fr["conj"] == 1
    t = fr["t"]
    ra, dec = L.taua_ra_of_date(np.array([t]))
    ha = float(L.lst_rad(np.array([t]))[0]) - ra
    los = L.enu(ha, dec)
    rng = np.random.default_rng(1203)
    chans = []
    for s in fr["slots"]:
        fid, R = s["fid"], s["R"]
        if want and fid not in want:
            continue
        acc, raw = {}, {}
        for c in s["cands"]:
            if c["verdict"] == 1 and np.vdot(c["v"], c["v"]).real > 0:
                k = (c["owner"], c["src"], c["xfer"])
                if k not in acc:
                    acc[k] = c["v"] / np.linalg.norm(c["v"])
                    raw[k] = c["v"].astype(np.complex64)
        if len(acc) < 2:
            continue
        keys = list(acc)
        V0 = np.array([acc[k] for k in keys]).T
        xf = np.array([k[2] == 1 for k in keys])
        N1 = RT.fit(G, R, V0, xf)[1]
        # The node's model: real autos, and each pair's product above the diagonal (its conjugate below).
        d = N1.diagonal().real.copy()
        sp = N1[pairs[:, 0], pairs[:, 1]].copy()
        N = np.diag(d).astype(complex)
        N[pairs[:, 0], pairs[:, 1]] = sp
        N[pairs[:, 1], pairs[:, 0]] = sp.conj()
        Rs = R - N
        nd = np.abs(d)
        mu = 2 * np.mean(nd) * np.sqrt(n / RT.NS)
        Xi, Yi = np.nonzero(isx)[0], np.nonzero(~isx)[0]
        px = np.abs(np.einsum("ij,ik,kj->j", V0[Xi].conj(), Rs[np.ix_(Xi, Yi)], V0[Yi]))
        sg = np.sqrt(
            (nd[Xi] @ np.abs(V0[Xi]) ** 2) * (nd[Yi] @ np.abs(V0[Yi]) ** 2) / RT.NS
        )
        z = px / np.maximum(sg, 1e-30)
        gate = xf & (z > Z_MIN)
        V1 = XP.xlanes(Rs, V0, ANCHOR * mu, isx, gate)
        upd = np.array(
            [
                gate[j] and not np.array_equal(V1[:, j], V0[:, j])
                for j in range(len(keys))
            ]
        )
        # Tau A's steering vector in the N^2 frame (lane_conj): D(f, e) = exp(i sign 2 pi f tau).
        w = np.zeros(n, complex)
        for e in range(len(ts)):
            if e2a[e] >= 0:
                w[e2a[e]] = np.exp(
                    1j * SIGN * 2 * np.pi * fid * CH_HZ * (pos[e] @ los) / RT.C
                )
        Qn = RT.orth(V0)
        Q1 = RT.orth(V1) if gate.any() else Qn
        Qp = RT.orth(TG.protect(V1, Qn, w, isx)) if gate.any() else Qn
        x2 = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
        probes = [x - Q @ (Q.conj().T @ x) for Q in (Q1, Qp) for x in (w, x2)]
        Vs, upd_s = successive(Rs, V0, ANCHOR * mu, isx, z, gate)
        Qs = RT.orth(Vs) if upd_s.any() else Qn
        Qsp = RT.orth(TG.protect(Vs, Qn, w, isx)) if upd_s.any() else Qn
        probes_s = [x - Q @ (Q.conj().T @ x) for Q in (Qs, Qsp) for x in (w, x2)]
        xfer_k = np.array([k[2] for k in keys])
        full_res = []
        for nf, sf in FULL_MODES:
            Vf, upd_f = successive_full(
                Rs, V0, ANCHOR * mu, isx, z, gate, xfer_k, nf, sf
            )
            Qf_ = RT.orth(Vf) if upd_f.any() else Qn
            Qfp = RT.orth(TG.protect(Vf, Qn, w, isx)) if upd_f.any() else Qn
            full_res.append(
                dict(
                    upd=upd_f.astype(np.int32),
                    v1=Vf[:, upd_f].T,
                    probes=np.array(
                        [x - Q @ (Q.conj().T @ x) for Q in (Qf_, Qfp) for x in (w, x2)]
                    ),
                )
            )
        resp = [
            np.vdot(w, p).real / np.vdot(w, w - Qn @ (Qn.conj().T @ w)).real
            for p in probes[0::2]
        ]
        print(
            "fid %d %.3f MHz K %d xfer %d updated %d (successive %d) mu %.4g  Tau A response vs node lanes: "
            "%.3f, protected %.3f"
            % (
                fid,
                fid * RT.CH,
                len(keys),
                xf.sum(),
                upd.sum(),
                upd_s.sum(),
                mu,
                resp[0],
                resp[1],
            )
        )
        chans.append(
            dict(
                fid=fid,
                R=R,
                d=d,
                s=sp,
                xfer=np.array([k[2] for k in keys], np.int32),
                lanes=np.array([raw[k] for k in keys]),
                w=w,
                z=np.where(xf, z, -1.0),
                upd=upd.astype(np.int32),
                v1=V1[:, upd].T,
                x2=x2,
                probes=np.array(probes),
                upd_s=upd_s.astype(np.int32),
                v1s=Vs[:, upd_s].T,
                probes_s=np.array(probes_s),
                full=full_res,
            )
        )
    iu = np.triu_indices(n)
    with open(out, "wb") as f:
        f.write(b"LANEINCH")
        f.write(
            struct.pack("<6i", 3, n, len(ts), len(pairs), len(chans), int(isx.sum()))
        )
        f.write(struct.pack("<8d", RT.NS, Z_MIN, ANCHOR, t, SIGN, *los))
        f.write(isx.astype(np.int32).tobytes())
        f.write(e2a.tobytes())
        f.write(pos.astype("<f8").tobytes())
        f.write(pairs.tobytes())
        for c in chans:
            K = len(c["xfer"])
            f.write(struct.pack("<4i", c["fid"], K, int(c["upd"].sum()), 0))
            f.write(c["R"][iu].astype(np.complex64).tobytes())
            f.write(c["d"].astype("<f8").tobytes())
            f.write(c["s"].astype(np.complex128).tobytes())
            f.write(c["xfer"].tobytes())
            f.write(c["lanes"].astype(np.complex64).tobytes())
            f.write(c["w"].astype(np.complex128).tobytes())
            f.write(c["z"].astype("<f8").tobytes())
            f.write(c["upd"].tobytes())
            f.write(c["v1"].astype(np.complex64).tobytes())
            f.write(c["x2"].astype(np.complex128).tobytes())
            f.write(c["probes"].astype(np.complex128).tobytes())
            f.write(struct.pack("<i", int(c["upd_s"].sum())))
            f.write(c["upd_s"].tobytes())
            f.write(c["v1s"].astype(np.complex64).tobytes())
            f.write(c["probes_s"].astype(np.complex128).tobytes())
            for r in c["full"]:
                f.write(struct.pack("<i", int(r["upd"].sum())))
                f.write(r["upd"].tobytes())
                f.write(r["v1"].astype(np.complex64).tobytes())
                f.write(r["probes"].astype(np.complex128).tobytes())
    print("t %.3f los %s: %d channels -> %s" % (t, np.round(los, 4), len(chans), out))


if __name__ == "__main__":
    main()
