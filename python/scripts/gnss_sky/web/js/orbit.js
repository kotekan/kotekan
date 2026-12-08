// SGP4 propagation (satellite.js, loaded as a global before the modules) to az/el at the site,
// and incremental sky tracks.

const S = window.satellite;
const DEG = Math.PI / 180;
const MU = 398600.4418;   // km^3/s^2
const RE = 6378.137;      // km
const C_KMS = 299792.458;

export function observer(site) {
    return {latitude: site.lat * DEG, longitude: site.lon * DEG, height: (site.alt || 0) / 1000};
}

// One element record from /api/elements -> a satellite with its SGP4 record and orbit summary.
export function makeSat(el) {
    const rec = S.twoline2satrec(el.tle[0], el.tle[1]);
    const n_rad_s = rec.no / 60;                       // rec.no is rad/min
    const a = Math.cbrt(MU / (n_rad_s * n_rad_s));
    const revs_day = rec.no * 1440 / (2 * Math.PI);
    const incl = rec.inclo / DEG;
    let orbit = "MEO";
    if (revs_day > 8) orbit = "LEO";
    else if (revs_day < 1.2) orbit = incl < 5 ? "GEO" : "IGSO";
    // TLE epoch: two-digit year + day of year
    const yr = rec.epochyr < 57 ? 2000 + rec.epochyr : 1900 + rec.epochyr;
    const epoch = Date.UTC(yr, 0, 1) / 1000 + (rec.epochdays - 1) * 86400;
    return Object.assign({}, el, {
        rec, orbit, epoch,
        elements: {
            a_km: a, alt_km: a - RE, period_min: 2 * Math.PI / rec.no, incl_deg: incl,
            ecc: rec.ecco, raan_deg: rec.nodeo / DEG, argp_deg: rec.argpo / DEG,
            norad: el.catnum || parseInt(el.tle[0].substring(2, 7), 10) || el.tle[0].substring(2, 7).trim(),
        },
        track: null,
    });
}

// az/el (deg) and range (km) at unix time t, or null if SGP4 fails.
export function look(sat, t, obs) {
    const date = new Date(t * 1000);
    const pv = S.propagate(sat.rec, date);
    if (!pv || !pv.position) return null;
    const ecf = S.eciToEcf(pv.position, S.gstime(date));
    const la = S.ecfToLookAngles(obs, ecf);
    return {az: la.azimuth / DEG, el: la.elevation / DEG, range: la.rangeSat};
}

// The point at radius R_km (default the GEO ring) seen from the site at az/el (deg), in ECEF km:
// the SBAS GEOs come as az/el at the receiver, and this lets another site see them too.
export function ecfFromLook(site, az, el, R_km = 42164) {
    const lat = site.lat * DEG, lon = site.lon * DEG;
    const P = S.geodeticToEcf({latitude: lat, longitude: lon, height: (site.alt || 0) / 1000});
    const e = Math.cos(el * DEG) * Math.sin(az * DEG), n = Math.cos(el * DEG) * Math.cos(az * DEG),
          u = Math.sin(el * DEG);
    const sl = Math.sin(lat), cl = Math.cos(lat), so = Math.sin(lon), co = Math.cos(lon);
    const d = {x: -so * e - sl * co * n + cl * co * u, y: co * e - sl * so * n + cl * so * u, z: cl * n + sl * u};
    const b = P.x * d.x + P.y * d.y + P.z * d.z;
    const c = P.x * P.x + P.y * P.y + P.z * P.z - R_km * R_km;
    const r = -b + Math.sqrt(b * b - c);
    return {x: P.x + r * d.x, y: P.y + r * d.y, z: P.z + r * d.z};
}

export function lookEcf(ecf, obs) {
    const la = S.ecfToLookAngles(obs, ecf);
    return {az: la.azimuth / DEG, el: la.elevation / DEG, range: la.rangeSat};
}

// Range rate (km/s) by a centred difference, and the Doppler it gives on a carrier (Hz).
export function rangeRate(sat, t, obs) {
    const a = look(sat, t - 0.5, obs), b = look(sat, t + 0.5, obs);
    return a && b ? b.range - a.range : null;
}
export const dopplerHz = (rr_kms, f_hz) => rr_kms == null ? null : -rr_kms / C_KMS * f_hz;

// Track sampling: LEO passes need fine steps, the MEO/GEO sky is smooth at minutes.
export function trackSpec(sat) {
    return sat.orbit === "LEO" ? {step: 15, past: 900, future: 600}
                               : {step: 120, past: 3 * 3600, future: 3600};
}

// Keep sat.track = {spec, i0, pts: [[t, az, el], ...]} on the grid of multiples of spec.step
// covering [t - past, t + future]. Moving forward only trims the old end and appends the new;
// a jump outside the cached span rebuilds.
export function updateTrack(sat, t, obs) {
    const spec = trackSpec(sat);
    const lo = Math.floor((t - spec.past) / spec.step);
    const hi = Math.ceil((t + spec.future) / spec.step);
    let tr = sat.track;
    if (!tr || hi < tr.i0 || lo > tr.i0 + tr.pts.length - 1 || lo < tr.i0) {
        tr = sat.track = {spec, i0: lo, pts: []};
    }
    while (tr.i0 < lo) { tr.pts.shift(); tr.i0++; }
    for (let i = tr.i0 + tr.pts.length; i <= hi; i++) {
        const ts = i * spec.step;
        const p = look(sat, ts, obs);
        tr.pts.push(p ? [ts, p.az, p.el] : [ts, null, null]);
    }
    return tr;
}
