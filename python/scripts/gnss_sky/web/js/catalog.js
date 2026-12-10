// What each constellation is and broadcasts, and the nav messages the receiver decodes.

export const SYSTEMS = {
    G: {name: "GPS", color: "#5aa9ff", owner: "United States"},
    E: {name: "Galileo", color: "#ffd166", owner: "European Union"},
    C: {name: "BeiDou", color: "#ff6b6b", owner: "China"},
    R: {name: "GLONASS", color: "#c792ea", owner: "Russia"},
    J: {name: "QZSS", color: "#f78fb3", owner: "Japan (Cabinet Office)"},
    S: {name: "SBAS", color: "#4fd1c5", owner: "Augmentation GEOs"},
    W: {name: "GuoWang", color: "#ff9f45", owner: "China (LEO broadband)"},
    X: {name: "CentiSpace", color: "#9be564", owner: "China (LEO augmentation, Beijing Future Navigation)"},
};
export const SYS_ORDER = ["G", "E", "C", "R", "J", "S", "W", "X"];

// CentiSpace-1 has no public ICD: what the gx10 measured (2026-12-06).
export const CS_ABOUT = "Two 2046-chip codes of the BeiDou B1I family at one code phase, in quadrature: " +
    "a pilot and a data code (0.5 ms BPSK symbols, 2000 per second, in bursts that start each GPS second; " +
    "1000 bit/s per the operator, so rate-1/2 coded). No broadcast ephemeris is decoded: the orbit is a TLE " +
    "and the clock a fit to the receiver's own passes.";

// Places for the demo mode's site picker.
export const PLACES = [
    {name: "DRAO, Penticton", lat: 49.321, lon: -119.624},
    {name: "Vancouver", lat: 49.283, lon: -123.121},
    {name: "New York", lat: 40.713, lon: -74.006},
    {name: "Quito (equator)", lat: -0.180, lon: -78.468},
    {name: "London", lat: 51.507, lon: -0.128},
    {name: "Cape Town", lat: -33.925, lon: 18.424},
    {name: "Beijing", lat: 39.904, lon: 116.407},
    {name: "Tokyo", lat: 35.676, lon: 139.650},
    {name: "Sydney", lat: -33.869, lon: 151.209},
    {name: "Longyearbyen (78° N)", lat: 78.223, lon: 15.646},
    {name: "McMurdo (78° S)", lat: -77.846, lon: 166.676},
];

// SBAS PRN -> service
const SBAS = {
    WAAS: [131, 133, 135, 138], EGNOS: [121, 123, 126, 136], GAGAN: [127, 128, 132],
    MSAS: [129, 137], SDCM: [125, 140, 141], BDSBAS: [130, 143, 144], KASS: [134],
    SouthPAN: [122],
};
export function sbasService(prn) {
    for (const [k, v] of Object.entries(SBAS)) if (v.includes(prn)) return k;
    return "SBAS";
}

// Signals: band label, carrier (MHz), and the receiver sigids/decoders that belong to it.
const SIG = {
    L1CA: {name: "L1 C/A", f: 1575.42, sig: /^GPS_L1CA/},
    // The underscore keeps L1C's pattern off GPS_L1CA.
    L1C: {name: "L1C", f: 1575.42, sig: /^GPS_L1C_/},
    L2C: {name: "L2C", f: 1227.60, sig: /^GPS_L2C/, nav: /^GPS_L2C/},
    // P(Y), semi-codeless: CHORD's L2PW chains and the standalone's pw_despread (GPS_L2W).
    L2P: {name: "L2 P(Y)", f: 1227.60, sig: /^GPS_L2(PW|W)/},
    L5: {name: "L5", f: 1176.45, sig: /^GPS_L5/, nav: /^GPS_L5/},
    E1: {name: "E1 OS", f: 1575.42, sig: /^GAL_E1/, nav: /^GAL_E1/},
    E5a: {name: "E5a", f: 1176.45, sig: /^GAL_E5A/, nav: /^GAL_E5A/},
    E5b: {name: "E5b", f: 1207.14, sig: /^GAL_E5B/, nav: /^GAL_E5B/},
    E6: {name: "E6 (HAS)", f: 1278.75, sig: /^GAL_E6/, nav: /^GAL_E6/},
    B1I: {name: "B1I", f: 1561.098, sig: /^BDS_B1I/},
    B1C: {name: "B1C", f: 1575.42, sig: /^BDS_B1C/},
    B2a: {name: "B2a", f: 1176.45, sig: /^BDS_B2A/, nav: /^BDS_B2A/},
    B2b: {name: "B2b", f: 1207.14, sig: /^BDS_B2B/, nav: /^BDS_B2B/},
    B2I: {name: "B2I", f: 1207.14},
    B3I: {name: "B3I", f: 1268.52, sig: /^BDS_B3I/, nav: /^BDS_B3I/},
    G1: {name: "L1OF", f: 1602.0, sig: /^GLO_L1OF/, nav: /^GLO_L1OF/},
    G2: {name: "L2OF", f: 1246.0, sig: /^GLO_L2OF/, nav: /^GLO_L2OF/},
    G2P: {name: "L2 P", f: 1246.0, sig: /^GLO_L2P/},
    G2C: {name: "L2OC (K only)", f: 1248.06, sig: /^GLO_L2OC/},
    G3: {name: "L3OC (K, M+)", f: 1202.025, sig: /^GLO_L3/, nav: /^GLO_L3/},
    SL1: {name: "L1", f: 1575.42, sig: /^SBAS_L1/},
    SL5: {name: "L5 DFMC", f: 1176.45, sig: /^SBAS_L5/, nav: /^SBAS_L5/},
    QL1: {name: "L1 C/A", f: 1575.42},
    QL1C: {name: "L1C", f: 1575.42},
    QL2C: {name: "L2C", f: 1227.60, sig: /^QZSS_L2C/},
    QL5: {name: "L5", f: 1176.45, sig: /^QZSS_L5/},
    QL6: {name: "L6 (CLAS/MADOCA)", f: 1278.75, sig: /^QZSS_L6/},
    W1202: {name: "1202 MCSK", f: 1202.025, sig: /^GW_1202/, nav: /^GW_/},
    XCL1: {name: "CL1", f: 1575.42},
    XCL5: {name: "CL5", f: 1176.45, sig: /^CS_1176$/},
};

function gpsBlock(name) {
    const m = /B(IIRM|IIR|IIF|IIIF|III)/.exec(name || "");
    return m ? m[1] : null;
}

// {block, signals: [{id, name, f, sig, nav}]} for one satellite.
export function broadcasts(sat) {
    let ids = [], block = null;
    if (sat.sys === "G") {
        block = gpsBlock(sat.name);
        ids = ["L1CA"];
        if (block === "III" || block === "IIIF") ids.push("L1C");
        if (block !== "IIR") ids.push("L2C");
        ids.push("L2P");
        if (block === "IIF" || block === "III" || block === "IIIF") ids.push("L5");
        block = block ? "Block " + block.replace("IIRM", "IIR-M") : null;
    } else if (sat.sys === "E") {
        ids = ["E1", "E5a", "E5b", "E6"];
    } else if (sat.sys === "C") {
        const bds3 = sat.prn >= 19;
        block = (bds3 ? "BDS-3 " : "BDS-2 ") + sat.orbit;
        ids = bds3 ? (sat.orbit === "GEO" ? ["B1I", "B3I", "B2b"] : ["B1I", "B1C", "B2a", "B2b", "B3I"])
                   : ["B1I", "B2I", "B3I"];
    } else if (sat.sys === "R") {
        ids = ["G1", "G2", "G2P", "G2C", "G3"];
    } else if (sat.sys === "S") {
        block = sbasService(sat.prn);
        ids = ["SL1", "SL5"];
    } else if (sat.sys === "J") {
        // QZS-5/6/7 (197, 200, 201) send no L2C.
        const block2 = [193, 194, 195, 196, 199].includes(sat.prn);
        block = ({194: "QZS-2", 195: "QZS-4", 196: "QZS-1R", 199: "QZS-3 (GEO)", 200: "QZS-6 (GEO)",
                  201: "QZS-7"})[sat.prn] || null;
        ids = block2 ? ["QL1", "QL1C", "QL2C", "QL5", "QL6"] : ["QL1", "QL1C", "QL5", "QL6"];
    } else if (sat.sys === "W") {
        ids = ["W1202"];
    } else if (sat.sys === "X") {
        block = "Group 05";
        ids = ["XCL1", "XCL5"];
    }
    return {block, signals: ids.map(id => Object.assign({id}, SIG[id]))};
}

// Nav messages: the message and the longest structure a fill bar can show (s), aligned to the
// system's time (BDT = GPST - 14 s).
export const NAV = {
    GPS_L5_CNAV: {name: "CNAV", msg: 6, what: "300-bit messages at 50 bit/s"},
    GPS_L2C_CNAV: {name: "CNAV", msg: 12, what: "300-bit messages at 25 bit/s"},
    GAL_E5BI_INAV: {name: "I/NAV", msg: 2, frame: 30, frame_name: "subframe",
                    what: "page pairs every 2 s, 30 s subframes, 12 min frame"},
    GAL_E1B_INAV: {name: "I/NAV", msg: 2, frame: 30, frame_name: "subframe",
                   what: "page pairs every 2 s, 30 s subframes"},
    GAL_E5AI_FNAV: {name: "F/NAV", msg: 10, frame: 50, frame_name: "subframe",
                    what: "10 s pages, 50 s subframes, 10 min frame"},
    GAL_E6B_CNAV: {name: "C/NAV (HAS)", msg: 1, msg_name: "page",
                   what: "1 s pages at 1000 symbols/s; HAS orbit, clock and bias corrections, each message Reed-Solomon coded over the satellites' pages"},
    BDS_B2A_BCNAV2: {name: "B-CNAV2", msg: 3, what: "3 s frames, LDPC coded"},
    BDS_B2B_BCNAV3: {name: "B-CNAV3", msg: 1, what: "1 s frames, LDPC coded"},
    BDS_B3I_D1: {name: "D1", msg: 6, frame: 30, frame_name: "frame",
                 what: "6 s subframes, 30 s frames, 12 min superframe"},
    SBAS_L5_DFMC: {name: "DFMC", msg: 1, what: "250-bit messages each second"},
    GLO_L2OF: {name: "GLONASS nav", msg: 2, msg_name: "string", frame: 30, frame_name: "frame",
               what: "2 s strings at 50 bit/s; strings 1-4 of each 30 s frame carry the satellite's own orbit and clock, the rest the almanac"},
    GLO_L3OC_NAV: {name: "GLONASS CDMA nav", msg: 3, msg_name: "string", frame: 9, frame_name: "ephemeris packet",
                   what: "3 s strings at 100 bit/s (rate-1/2 coded, 200 symbols/s); types 10-12 back to back carry the satellite's own orbit and clock, type 20 the almanac"},
    GW_1202: {name: "Low-rate nav", msg: 3, frame: 12, frame_name: "page cycle",
              what: "3 s pages at 250 symbols/s; pages 1-4 every 12 s carry the satellite's own orbit and clock, re-issued every 5 min"},
    GW_CSK: {name: "CSK relay", sig: "1202", msg: 1, msg_name: "message", frame: 9, frame_name: "superframe",
             what: "1 s messages, 1464 bits LDPC coded: two GPS/Galileo/BeiDou orbits and clocks each second (18 per 9 s superframe) and a GuoWang almanac entry"},
};
// GuoWang's pages and superframes run on BeiDou time, as BeiDou's do; GLONASS's strings and
// frames on UTC (Moscow time, UTC + 3 h).
const NAV_SYS_OFFSET = {C: -14, W: -14, R: -18};

// Seconds into the current message and frame for a decoder at unix time t.
export function navPhase(navId, sys, t) {
    const n = NAV[navId];
    if (!n || !n.msg) return null;
    const ts = t - 315964800 + 18 + (NAV_SYS_OFFSET[sys] || 0);
    return {
        msg: ((ts % n.msg) + n.msg) % n.msg,
        frame: n.frame ? ((ts % n.frame) + n.frame) % n.frame : null,
    };
}

// The signal a receiver chain (sigid) or decoder belongs to, within a satellite's broadcasts.
export const matchSig = (signals, sigid) => signals.find(s => s.sig && s.sig.test(sigid));
export const matchNav = (signals, navId) => signals.find(s => s.nav && s.nav.test(navId));
