"""Named GNSS signals for the broker's --signal.

A chain's code constants (constellation, carrier, chip rate, code length, long-code segments
and epoch, overlay length) all fail silently when mistyped: with a wrong overlay length the
seed lands in an effectively random one of the overlay periods. --signal sets them from one
name.

The source of truth is lib/stages/gnss/gnssSignal.hpp, whose `SignalDescriptor`s build the
trackers' replica bank. They come here through the interface golden (iface.py): the signals
section kotekan builds from the same descriptors, so the two cannot drift apart, a name the
golden does not define is an error at startup, and no kotekan tree is needed.

A chain is a pair. The search acquires the primary code; the tracker despreads the long code
with the secondary built in:

    gps_l5   GPS_L5_Q    10230 chips / 1 ms      GPS_L5_Q_NH    204600 / 20 ms
    gal_e5a  GAL_E5A_Q   10230 chips / 1 ms      GAL_E5A_Q_CS  1023000 / 100 ms
    gps_l2c  GPS_L2C_CM  10230 chips / 20 ms     GPS_L2C_CL     767250 / 1.5 s

so `long_code_segments` = long.code_length / primary.code_length and `long_code_epoch_s` =
long.code_period_s. Where no long descriptor exists (B1C, E1C) the same two numbers come
from the primary's own `secondary_length`, which must agree with the pair wherever both are
defined (`_derive` enforces it; selftest.py cross-checks the derived values).

Receiver-scope constants are not set here: --hops-per-sec (the F-engine's record geometry,
the same for every signal on the instrument) and code_doppler_sign (a decode convention).
"""
import re

from . import iface

# name prefix -> the single-letter constellation the broker and RINEX both use
# (W: GuoWang and X: CentiSpace-1, neither with a RINEX letter; transit_windows.py uses W too)
_SYS = {
    "GPS": "G",
    "GAL": "E",
    "BDS": "C",
    "GLO": "R",
    "SBAS": "S",
    "QZSS": "J",
    "GW": "W",
    # CentiSpace-1 has its own letter: a TLE-table constellation like GuoWang (TLE_SYS),
    # its store from its own --gw-table.
    "CS": "X",
}

# Constellations with no broadcast ephemeris, whose orbits and clocks come from a TLE table
# (--gw-table, gnss_ephemeris.load_gw_table): GuoWang and CentiSpace-1. GuoWang's own extras
# (its nav pages, CSK relays, boresight transits, bootstrap) stay keyed on W alone.
TLE_SYS = ("W", "X")


def _load_descriptors(doc=None):
    """{name: (carrier_hz, chip_rate_hz, code_length, code_period_s, secondary_length)}, from
    the signals section of an interface document (default: the golden)."""
    sigs = (doc if doc is not None else iface.golden().doc)["sections"]["signals"]
    out = {}
    for name, d in sigs.items():
        out[name] = (
            iface.dbl(d["carrier_hz"]),
            iface.dbl(d["chip_rate_hz"]),
            d["code_length"],
            iface.dbl(d["code_period_s"]),
            d["secondary_length"],
        )
    if not out:
        raise RuntimeError(
            "the interface golden holds no signal descriptors. Failing at the door rather "
            "than silently serving an empty registry."
        )
    return out


# chain key -> (primary descriptor, long/tracker descriptor or None, min_prn or None)
#
# min_prn 19 marks the BDS-3-only signals (B1C, B2a, B2b). A BDS-2 satellite carries none of
# them yet passes every visibility, ephemeris and health gate, so only capability excludes it.
# A min_prn also implies --signal-capability: the IGS registry's block types decide
# (prnmap.signal_incapable_prns), because some PRNs below 19 (C11-C14) are BDS-3 satellites.
# The PRN floor is the fallback when the registry is unreadable.
_CHAINS = {
    # L1 C/A has no secondary: the tracker code tiles twenty periods into one 20 ms LNAV bit, so
    # a record crosses at most one bit edge. Bit edges fall on GPS time mod 20 ms, so the model
    # places the bit from absolute time, as it places B3I's NH20 segment.
    "gps_l1ca": ("GPS_L1CA", "GPS_L1CA_BIT", None),
    "gps_l1c": ("GPS_L1C_P", None, None),
    "gps_l2c": ("GPS_L2C_CM", "GPS_L2C_CL", None),
    "gps_l5": ("GPS_L5_Q", "GPS_L5_Q_NH", None),
    # SBAS L5: the WAAS GEOs (PRNs 131, 133, 135, 138) on the I5 code of the GPS L5 family, the
    # only component (data, no pilot), under the 2 ms Manchester pair; RINEX S records give their
    # state vectors (#190 coverage).
    "sbas_l5": ("SBAS_L5_I", "SBAS_L5_I_MC", None),
    # SBAS L1: the same GEOs on the C/A code family, data only, 500 sps. The tracker code tiles
    # two periods into one 2 ms symbol, as SBAS_L5_I_MC's pair does on L5.
    "sbas_l1": ("SBAS_L1", "SBAS_L1_SYM", None),
    # QZSS L5: the Q5 pilot of the QZSS satellites (PRNs 193..202), GPS L5's structure with the
    # NH20 tiled into the tracker code; RINEX J records, keyed by PRN (Jnn + 192).
    "qzss_l5": ("QZSS_L5_Q", "QZSS_L5_Q_NH", None),
    # QZSS L2C: GPS L2C's structure on the QZSS rows of the L2C tables (PRNs 193..202), the
    # same CM/CL pair as gps_l2c. Block III (QZS-5/6/7) sends no L2 signal.
    "qzss_l2c": ("QZSS_L2C_CM", "QZSS_L2C_CL", None),
    # E1-C is the dataless OS pilot under the shared CS25; the tracker code bakes it into one
    # 100 ms code, as the E5a-Q CS100, and the model places it from absolute time.
    "gal_e1c": ("GAL_E1C", "GAL_E1C_CS", None),
    "gal_e5a": ("GAL_E5A_Q", "GAL_E5A_Q_CS", None),
    "gal_e5b": ("GAL_E5B_Q", "GAL_E5B_Q_CS", None),
    "gal_e6": ("GAL_E6_C", "GAL_E6_C_CS", None),
    "bds_b1c": ("BDS_B1C_P", None, 19),
    "bds_b2a": ("BDS_B2A_P", "BDS_B2A_P_CS", 19),
    "bds_b2b": ("BDS_B2B_I", None, 19),
    # B3I is broadcast by BDS-2 and BDS-3 alike, so no min_prn and no capability gate: every
    # BeiDou PRN is predicted, mapped and seeded (prn_floor).
    "bds_b3i": ("BDS_B3I", "BDS_B3I_NH", None),
    # B1I is on BDS-2 and BDS-3 alike, as B3I, with the same D1 NH20: no min_prn and no
    # capability gate. The tracker code bakes the NH20 into a 20 ms code, which the GEOs' D2
    # message (no NH) does not fit; none rises here.
    "bds_b1i": ("BDS_B1I", "BDS_B1I_NH", None),
    # L3OC is GLONASS's CDMA signal, on the K generations and the modernised M+ only (the plain
    # GLO-M satellites, half the constellation, broadcast FDMA alone). The IGS registry's block
    # types decide (prnmap.signal_incapable_prns); no PRN floor can, since the generations are
    # interspersed across the slots. The chains yaml arms --signal-capability on the chain.
    "glo_l3oc": ("GLO_L3OC_P", "GLO_L3OC_P_NH", None),
    # L2OC is on the K generations alone (M+ carries L3OC only), so the same registry gate cuts
    # it to fewer slots. The tracker code bakes the 1 s OC2 into the 20 ms primary; the clock is
    # kept mod 20 ms, as gps_l2c's is, and the 1 s segment is placed from absolute time.
    "glo_l2oc": ("GLO_L2OC_P", "GLO_L2OC_P_OC", None),
    # L2OF is GLONASS's FDMA signal, on every satellite: one code, each satellite on its own
    # carrier, carrier_hz + k * FDMA_SPACING_HZ (prn_carrier_hz). The node takes k per slot from
    # its config; the tracker code tiles the 10 ms Manchester halves of a 20 ms bit.
    "glo_l2of": ("GLO_L2OF", "GLO_L2OF_MC", None),
    # L2 P is GLONASS's high-accuracy FDMA signal on the L2OF carriers, in quadrature with it: one
    # 1 s code (5.11 Mcps, not in the ICD; glonassPCode.hpp) on every satellite. The primary is
    # its first millisecond, so the code phase and clock are kept mod 1 ms, as L2OF's are mod one
    # C/A period, and the millisecond within the second is placed from absolute time, as L2OC's
    # 20 ms period is. Some satellites carry 4 ms data symbols on the 1 s grid, others none.
    "glo_l2p": ("GLO_L2P_MS", "GLO_L2P", None),
    # GuoWang (China's LEO broadband constellation, #227): the 1202.025 MHz BPSK code, one 2 ms
    # frame of [1 ms code | 1 ms data] with the data half zeroed in the replica. PRN = G2' code
    # phase + 1 (1..2047), and codes are shared between satellites. No broadcast ephemeris: the
    # geometry is the TLE table of scripts/gnss/site/gw_ephem_table.py.
    "gw_1202": ("GW_1202", None, None),
    # CentiSpace-1 (1176.45 MHz): two 1 ms codes of the B1I Gold family per satellite, in
    # quadrature, each its own PRN = G2 shift + 1. No broadcast ephemeris: the geometry and the
    # code epoch (clk_s = -theta) are a TLE table in gw_ephem_table.py's layout.
    "cs_1176": ("CS_1176", None, None),
}

# Chains whose satellites are separated by carrier, and the channel spacing (glonassCACode.hpp
# L2OF_CHANNEL_SPACING_HZ).
FDMA_CHAINS = {"glo_l2of", "glo_l2p"}

# Chains whose tracked code carries the navigation data itself: no pilot, so the symbols are
# wiped before integration. GuoWang's ranging half carries its low-rate symbols, and L2 P data on
# some satellites. Every other chain tracks a pilot.
DATA_ONLY_CHAINS = {
    "gps_l1ca",
    "sbas_l5",
    "sbas_l1",
    "bds_b2b",
    "bds_b3i",
    "bds_b1i",
    "glo_l2of",
    "glo_l2p",
    "gw_1202",
}
FDMA_SPACING_HZ = 437.5e3


def fdma_offsets(key):
    """{prn: carrier offset from the chain's carrier, Hz} for an FDMA chain, from broadcast
    ephemeris (gnss_ephemeris.glonass_freq_channels); {} for any other chain."""
    if key not in FDMA_CHAINS:
        return {}
    import gnss_ephemeris

    return {
        prn: k * FDMA_SPACING_HZ
        for prn, k in gnss_ephemeris.glonass_freq_channels().items()
    }


def prn_carrier_hz(args, prn):
    """The satellite's own carrier: args.carrier_hz plus its FDMA offset (args.fdma_df, set at
    startup; absent or empty for a CDMA chain). For converting a range rate to a Doppler. The
    code-rate terms keep args.carrier_hz, as the node's seed propagation does."""
    return args.carrier_hz + (getattr(args, "fdma_df", None) or {}).get(prn, 0.0)


# RF band names, keyed by carrier in MHz rounded to 1 kHz. This is the column a viewer groups
# by, not the signal's own name: Galileo E5a and GPS L5 are both the L5 band (they share
# 1176.45 MHz, and so a receiver), while E5a-Q and L5-Q are different signals within it.
# Module-level so carriers_for_chains can name a carrier without a SignalDef; band_of_freq_id
# takes the (carrier, name) pairs it returns.
RF_BAND_BY_CARRIER = {
    1575.42: "L1",  # GPS L1 C/A + L1C, Galileo E1, BeiDou B1C
    1227.60: "L2",  # GPS and QZSS L2C
    1176.45: "L5",  # GPS L5, Galileo E5a, BeiDou B2a
    1207.14: "E5b",  # Galileo E5b, BeiDou B2b/B2I
    1278.75: "E6",  # Galileo E6
    1268.52: "B3",  # BeiDou B3I
    1202.025: "L3",  # GLONASS L3OC
    1561.098: "B1I",  # BeiDou B1I (BDS-2 and BDS-3)
    1246.00: "G2",  # GLONASS L2OF
    1248.06: "G2",  # GLONASS L2OC
}

# CHORD's F-engine channel pitch (1600 MHz / 8192). freq_id is a physical bin index, so a
# channel's centre is exactly freq_id * this (channel_width_hz in config/chord_gnss_node.yaml,
# and the same constant in gnssRecordChain.cpp).
FREQ_ID_MHZ = 0.1953125

# How far from a carrier a channel may sit and still be named for that band. The widest
# signal flown is BPSK(10), a 10.23 MHz mainlobe half-width, so 12 MHz admits the whole
# mainlobe and a little shoulder and rejects a channel that belongs to no tracked band.
_BAND_CLAIM_MHZ = 12.0


def carriers_for_chains(chain_names):
    """Sorted [(carrier MHz, band name)] for the given chain names: the declared band set.

    Carriers come from gnssSignal.hpp via the descriptor table; the config only declares
    which chains the receiver flies. Unknown names are skipped rather than fatal: this feeds
    a health panel, and a typo should cost a label, not a chain.
    """
    out = []
    for name in chain_names or []:
        key = str(name).strip().lower()
        if not key:
            continue
        try:
            sig = get(key)
        except Exception:
            continue
        mhz = round(sig.carrier_hz / 1e6, 3)
        if mhz not in [c for c, _ in out]:
            out.append((mhz, RF_BAND_BY_CARRIER.get(mhz, "%.2fMHz" % mhz)))
    return sorted(out)


def band_of_freq_id(freq_id, carriers):
    """(band name, carrier MHz) for the RF band a CHORD channel sits in; (None, None) if none.

    `carriers` must be the declared set (carriers_for_chains of the broker's --rf-bands), not
    the full RF_BAND_BY_CARRIER table. With the full table, E5b's lower shoulder (about
    1199-1202 MHz) sits nearer GLONASS L3OC's 1202.025 MHz carrier than E5b's 1207.14 and is
    named L3, a band CHORD does not fly.

    Among the candidates the nearest carrier wins, not containment: bds_b3i's BPSK(10)
    mainlobe (1268.52 MHz) reaches gal_e6's carrier at 1278.75, so the occupied bands overlap.
    Nearest splits at the midpoint and gives the same answer on every instance. A channel
    more than _BAND_CLAIM_MHZ from every candidate is unnamed.

    `freq_id` is the absolute F-engine bin index, never a local comb index: nodes hold
    different channel subsets, so a local index yields a wrong band.
    """
    if freq_id is None:
        return (None, None)
    try:
        mhz = float(freq_id) * FREQ_ID_MHZ
    except (TypeError, ValueError):
        return (None, None)
    best, best_d = None, None
    for carrier, name in carriers:
        d = abs(mhz - float(carrier))
        if best_d is None or d < best_d:
            best, best_d = (name, float(carrier)), d
    if best is None or best_d > _BAND_CLAIM_MHZ:
        return (None, None)
    return best


class SignalDef(object):
    """One named chain: constellation x band x code, frozen at construction."""

    __slots__ = (
        "key",
        "primary",
        "long",
        "constellation",
        "carrier_hz",
        "chip_rate_hz",
        "code_length",
        "code_period_s",
        "long_code_segments",
        "long_code_epoch_s",
        "nh_overlay_len",
        "min_prn",
    )

    def __init__(self, key, descs=None):
        descs = descs if descs is not None else _load_descriptors()
        if key not in _CHAINS:
            raise KeyError(
                "unknown signal %r; known: %s" % (key, ", ".join(sorted(_CHAINS)))
            )
        prim, lng, min_prn = _CHAINS[key]
        for n in (prim, lng):
            if n is not None and n not in descs:
                raise KeyError(
                    "signal %s names descriptor %s, which is not in the interface "
                    "golden (gnssSignal.hpp at kotekan %s)"
                    % (key, n, iface.golden().commit)
                )
        c_hz, chip, clen, per, sec = descs[prim]
        self.key, self.primary, self.long = key, prim, lng
        self.constellation = _SYS[prim.split("_")[0]]
        self.carrier_hz, self.chip_rate_hz = c_hz, chip
        self.code_length, self.code_period_s = clen, per
        self.min_prn = min_prn
        self.long_code_segments, self.long_code_epoch_s = _derive(descs, prim, lng)
        self.nh_overlay_len = sec or self.long_code_segments

    # -- derived, so no caller recomputes them differently -------------------------
    # See RF_BAND_BY_CARRIER.
    _RF_BAND = RF_BAND_BY_CARRIER

    @property
    def rf_band(self):
        """The front-end band this signal sits in -- L1, L2, L5, ... Falls back to the
        carrier in MHz so an unmapped signal is still grouped consistently rather than
        silently merged with something else."""
        mhz = round(self.carrier_hz / 1e6, 3)
        return self._RF_BAND.get(mhz, "%.2fMHz" % mhz)

    # Human names, derived from the descriptor name rather than typed a second time, so a new
    # descriptor is named correctly as soon as it is added.
    _SYS_NAME = {
        "GPS": "GPS",
        "GAL": "Galileo",
        "BDS": "BeiDou",
        "GLO": "GLONASS",
        "SBAS": "SBAS",
        "QZSS": "QZSS",
        "GW": "GuoWang",
        "CS": "CentiSpace",
    }

    @property
    def short(self):
        """Column-header form, naming the code the tracker follows: L5-Q, E5a-Q, B2a-P,
        L2C-CL, L1CA, L3OC-P. That is the primary, unless the long code is another code
        rather than the primary under its overlay: L2C acquires on CM but tracks CL, and L2 P
        acquires on its first millisecond but tracks the whole code.

        Only an A/B band suffix after a letter and a digit is lowercased (E5A -> E5a,
        B2B -> B2b); every other part keeps the descriptor's case, so L2C, B1C, L1CA and L3OC
        stay as conventionally written."""
        code = self.primary
        if self.long and not self.long.startswith(self.primary + "_"):
            code = self.long
        out = []
        for p in code.split("_")[1:]:
            m = re.match(r"^([A-Z]\d)([AB])$", p)
            out.append(m.group(1) + m.group(2).lower() if m else p)
        return "-".join(out)

    @property
    def label(self):
        """Table form: 'GPS L5-Q', 'Galileo E5a-Q'."""
        return "%s %s" % (
            self._SYS_NAME.get(self.primary.split("_")[0], "?"),
            self.short,
        )

    def __repr__(self):
        return "SignalDef(%s: %s%s, %.3f MHz, %d chips @ %.4f Mcps, %d x %.4g s)" % (
            self.key,
            self.primary,
            "/" + self.long if self.long else "",
            self.carrier_hz / 1e6,
            self.code_length,
            self.chip_rate_hz / 1e6,
            self.long_code_segments,
            self.long_code_epoch_s,
        )


def _derive(descs, prim, lng):
    """(long_code_segments, long_code_epoch_s), from the pair when there is one.

    Where both the primary's secondary_length and a long descriptor exist they must agree:
    they state the same fact, so a disagreement means the header is inconsistent and raises
    ValueError rather than picking one."""
    _, _, clen, per, sec = descs[prim]
    from_sec = (sec, per * sec) if sec else None
    from_long = None
    if lng is not None:
        _, _, l_len, l_per, _ = descs[lng]
        if l_len % clen:
            raise ValueError(
                "%s (%d chips) is not a whole number of %s periods (%d)"
                % (lng, l_len, prim, clen)
            )
        from_long = (l_len // clen, l_per)
    if from_sec and from_long and from_sec[0] != from_long[0]:
        raise ValueError(
            "%s: secondary_length %d disagrees with %s/%s = %d"
            % (prim, from_sec[0], lng, prim, from_long[0])
        )
    got = from_long or from_sec
    if got is None:
        # No secondary and no long code: the primary is the whole code (GPS L1 C/A).
        return 1, per
    return got


def get(key):
    return SignalDef(key)


def prn_floor(sysc, key=None):
    """The lowest PRN a chain predicts, maps and dead-reckons while no signal-capability set
    decides: the broker's almanac floor, and its dead-reckon floor when --dr-min-prn is unset.

    A named signal gives its own min_prn (19 for the BDS-3-only B1C, B2a and B2b), and one
    without a min_prn has no floor: B3I is on BDS-2 and BDS-3 alike, and C06-C08 and C11-C14
    carry it. A BeiDou chain that names no signal keeps 19, since its code may be a BDS-3-only
    one; every other constellation starts at 1."""
    if key:
        return _CHAINS[key][2] or 1
    return 19 if sysc == "C" else 1


def describe():
    """One line per chain -- what `--signal help` prints."""
    descs = _load_descriptors()
    return "\n".join("  %-10s %s" % (k, SignalDef(k, descs)) for k in sorted(_CHAINS))


if __name__ == "__main__":
    print(describe())
