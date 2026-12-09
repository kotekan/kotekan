// The position menu (top left, beside Health): the PVT self-survey's offset from the configured
// site, over the whole array, per constellation and per signal, on an east/north plot with up
// beside it, then tabled, then each satellite's post-fit residual. Offsets only: the server never
// sends the site. Polled every 15 s, the server's recompute period.

import {SYSTEMS} from "./catalog.js";

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (x, n = 1) => x == null || !isFinite(x) ? "–" : Number(x).toFixed(n);
const sgn = (x, n = 1) => x == null || !isFinite(x) ? "–" : (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(n);
const pm = (x, s) => `${sgn(x)} <small>± ${fmt(s)}</small>`;
// A chain's constellation, from its name (gps_l5 -> G).
const CHAIN_SYS = {gps: "G", gal: "E", bds: "C", glo: "R", qzss: "J", sbas: "S", gw: "W", cs: "X"};
const chainSys = c => CHAIN_SYS[String(c).split("_")[0]] || "G";

let pos = null;
// "klob": the solutions with GPS's broadcast Klobuchar, as the observables applied it; else one of
// the server's other ionosphere models (d.iono: "map" CODE's global map, "gal" NeQuick-G, "bdgim",
// "bds" BeiDou's Klobuchar), when it has that one. Remembered in this browser.
let iono = "map";
try { iono = localStorage.getItem("gnss-sky.pos-iono") || "map"; } catch (e) { /* no storage */ }
// "has": the solutions from the measurements Galileo HAS corrects (orbit, clock, code bias), when
// the server has HAS corrections; "sbas": from the GPS measurements WAAS corrects (orbit, clock;
// SBAS L5, in test); "brdc": the broadcast orbits and clocks. Remembered too.
let orbits = "brdc";
try { orbits = localStorage.getItem("gnss-sky.pos-orbits") || "brdc"; } catch (e) { /* no storage */ }
// "ema": each solution as the server's ~10-min running average for a fixed receiver (held through a
// spell with no fix); "now": the latest fix. Remembered too.
let smooth = "ema";
try { smooth = localStorage.getItem("gnss-sky.pos-smooth") || "ema"; } catch (e) { /* no storage */ }
const PRODUCT = {FIN: "final", RAP: "rapid", P0D: "today's prediction", P1D: "yesterday's prediction"};
const IONO_ORDER = ["map", "gal", "bdgim", "bds"];
const ionoSet = d => (iono !== "klob" && d.iono && d.iono[iono]) ? d.iono[iono] : d;
const ORBITS = {has: "Galileo HAS", sbas: "WAAS"};
const chosen = d => { const b = ionoSet(d); return (orbits !== "brdc" && b[orbits]) ? b[orbits] : b; };

export async function fetchPosition(app) {
    try {
        const d = await (await fetch("api/position")).json();
        if (!d || !d.t) { $("pos-btn").hidden = true; return; }
        $("pos-btn").hidden = false;
        pos = d;
        app.position = d;
        app.posSet = chosen(d);
        renderPosition(app);
    } catch (e) { /* keep the last */ }
}

function label(app, chain) {
    const c = (app.cfg.chains || []).find(x => x.chain === chain);
    return c ? (c.short || c.chain) : chain;
}

// What the plot and table show, remembered in this browser: legend entries hidden ("all", a system
// letter, "gw") and the systems whose chains are listed and plotted.
let hidden = new Set(), expanded = new Set();
try {
    const v = JSON.parse(localStorage.getItem("gnss-sky.pos-view")) || {};
    hidden = new Set(v.hidden || []);
    expanded = new Set(v.expanded || []);
} catch (e) { /* no storage */ }
const saveView = () => {
    try { localStorage.setItem("gnss-sky.pos-view", JSON.stringify({hidden: [...hidden], expanded: [...expanded]})); }
    catch (e) { /* no storage */ }
};

// Every solution as {id, kind (all | sys | sig | gw), name, sys, leg (its legend entry), r}: the
// array, then each constellation followed by its chains, then GuoWang's batch.
function solutions(d, app, gw) {
    const out = [];
    const ema = smooth === "ema" && d.ema ? d.ema : null;
    // a solution's fix, or its running average when smoothing (which outlives a missing fix)
    const pick = (id, r) => ema ? ema[id] || null : r || null;
    const all = pick("all", d.all);
    if (all) out.push({id: "all", kind: "all", name: "All", sys: null, leg: "all", r: all});
    const sigNames = new Set(Object.keys(d.by_signal || {}).filter(g => d.by_signal[g]));
    const sysNames = new Set(Object.keys(d.by_sys || {}).filter(k => d.by_sys[k]));
    if (ema) for (const k of Object.keys(ema)) {
        if (k.startsWith("sig:")) sigNames.add(k.slice(4));
        if (k.startsWith("sys:")) sysNames.add(k.slice(4));
    }
    const sigs = [...sigNames].sort().map(g => [g, pick("sig:" + g, (d.by_signal || {})[g])]).filter(([, r]) => r);
    // GuoWang's own fix sits under its batch, below; it has no constellation row of its own
    const have = new Set([...sysNames, ...sigs.map(([g]) => chainSys(g))].filter(k => k !== "W"));
    for (const sy of Object.keys(SYSTEMS).filter(k => have.has(k))) {
        const chains = sigs.filter(([g]) => chainSys(g) === sy);
        out.push({id: "sys:" + sy, kind: "sys", name: SYSTEMS[sy]?.name || sy, sys: sy, leg: sy,
                  r: pick("sys:" + sy, (d.by_sys || {})[sy]), n_chains: chains.length,
                  bcastAll: chains.length > 0 && chains.every(([g]) => (d.broadcast || []).includes(g))});
        for (const [g, r] of chains) out.push({id: "sig:" + g, kind: "sig", name: label(app, g), sys: sy, leg: sy, r,
                                               bcast: (d.broadcast || []).includes(g)});
    }
    const wChains = sigs.filter(([g]) => chainSys(g) === "W");
    const batch = gw && !gw.refused && gw.d_e != null ? gw : null;
    if (batch || wChains.length) {
        out.push({id: "gw", kind: "gw", name: "GuoWang", sys: "W", leg: "gw", r: batch, n_chains: wChains.length});
        for (const [g, r] of wChains) out.push({id: "sig:" + g, kind: "sig", name: label(app, g), sys: "W", leg: "gw", r});
    }
    return out;
}
const plotted = it => it.r && !hidden.has(it.leg) && (it.kind !== "sig" || expanded.has(it.sys));
let items = new Map();  // id -> item, of the last render, for the tooltip

// Plot scales (m). The fit takes the array with its 1-sigma, the constellations' points and the
// trail, so one wild signal does not set the scale; anything beyond it is pinned to the edge.
const SCALES = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];
let zoom = null;  // an index into SCALES, or null: fit
let fitIdx = 0;   // the index the last fit chose, where + and - start from
const scaleIdx = v => { const i = SCALES.findIndex(x => v <= x); return i < 0 ? SCALES.length - 1 : i; };

// An arrowhead at (x, y) pointing along ang (rad, screen coordinates).
function arrow(x, y, ang, c, cls) {
    const p = (r, a) => `${(x + r * Math.cos(ang + a)).toFixed(1)},${(y + r * Math.sin(ang + a)).toFixed(1)}`;
    return `<polygon points="${p(4, 0)} ${p(5, 2.5)} ${p(5, -2.5)}" class="pt ${cls}" style="fill:${c}"/>`;
}

const colourOf = it => it.sys ? SYSTEMS[it.sys]?.color || "#9fb3ff" : "#ffffff";
const KINDS = ["sig", "sys", "gw", "all"];  // drawing order: the array on top

// A marker: the array a large white disc, a constellation a disc, a chain a ring, GuoWang's batch
// a diamond.
function marker(it, x, y) {
    const c = colourOf(it);
    if (it.kind === "sig") return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" class="pt pk-sig" style="stroke:${c}"/>`;
    if (it.kind === "gw") {
        const q = 5.5;
        return `<polygon points="${x},${(y - q).toFixed(1)} ${(x + q).toFixed(1)},${y} ${x},${(y + q).toFixed(1)} ${(x - q).toFixed(1)},${y}" class="pt" style="fill:${c}"/>`;
    }
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${it.kind === "all" ? 5.5 : 4.5}" class="pt" style="fill:${c}"/>`;
}

function plot(d, sols) {
    // one SVG, E/N and then U beside it, scaled to the panel's width (CSS); its units are about
    // pixels at the panel's full width
    const W = 560, H = 560, cx = W / 2, cy = H / 2, R = 262, UW = 110, GAP = 16;
    const hist = hidden.has("all") ? [] : d.hist || [];
    const shown = sols.filter(plotted);
    const core = shown.filter(it => it.kind !== "sig");
    const fit = scaleIdx(Math.max(1, ...core.map(({kind, r}) => kind === "all"
        ? Math.max(Math.abs(r.d_e) + r.sigma_e, Math.abs(r.d_n) + r.sigma_n)
        : Math.max(Math.abs(r.d_e), Math.abs(r.d_n))), ...hist.map(p => Math.max(Math.abs(p[1]), Math.abs(p[2])))));
    const ufit = scaleIdx(Math.max(1, ...core.map(({kind, r}) => Math.abs(r.d_u) + (kind === "all" ? r.sigma_u : 0)),
        ...hist.map(p => Math.abs(p[3]))));
    fitIdx = fit;
    const span = SCALES[zoom != null ? zoom : fit], uspan = SCALES[zoom != null ? zoom : ufit];
    const k = R / span;
    let svg = `<svg class="posplot" viewBox="0 0 ${W + GAP + UW} ${H}" preserveAspectRatio="xMidYMid meet">` +
        `<defs><clipPath id="pclip"><circle cx="${cx}" cy="${cy}" r="${R}"/></clipPath></defs>` +
        [1, 0.75, 0.5, 0.25].map(f => `<circle cx="${cx}" cy="${cy}" r="${R * f}" class="ring"/>`).join("") +
        `<path d="M${cx - R} ${cy}H${cx + R}M${cx} ${cy - R}V${cy + R}" class="axis"/>` +
        `<text x="${cx + R - 2}" y="${cy - 5}" text-anchor="end">E</text><text x="${cx + 5}" y="${cy - R + 12}">N</text>` +
        `<text x="${cx + 4}" y="${cy + R - 5}">${span} m</text><text x="${cx + 4}" y="${cy + R / 2 - 5}">${span / 2}</text>`;
    if (hist.length > 1)
        svg += `<g clip-path="url(#pclip)"><polyline class="trail" points="${hist.map(p => `${(cx + p[1] * k).toFixed(1)},${(cy - p[2] * k).toFixed(1)}`).join(" ")}"/></g>`;
    // each solution one group, keyed for the hover: its 1-sigma ellipse (always for the array,
    // otherwise only while hovered) and its marker; an off-scale one an arrow on the edge
    for (const kind of KINDS) {
        for (const it of shown) {
            if (it.kind !== kind) continue;
            const r = it.r, c = colourOf(it), dist = Math.hypot(r.d_e, r.d_n), off = dist > span;
            const f = off ? span / dist : 1, x = cx + r.d_e * f * k, y = cy - r.d_n * f * k;
            svg += `<g data-k="${it.id}" data-leg="${it.leg}" class="pk-${kind}">`;
            if (!off)
                svg += `<ellipse cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" rx="${Math.max(1, r.sigma_e * k).toFixed(1)}" ` +
                       `ry="${Math.max(1, r.sigma_n * k).toFixed(1)}" class="ell pk-${kind}${kind === "all" ? "" : " hov"}" style="stroke:${c}" clip-path="url(#pclip)"/>`;
            svg += (off ? arrow(x, y, Math.atan2(-r.d_n, r.d_e), c, `pk-${kind}`) : marker(it, x, y)) + `</g>`;
        }
    }
    const ku = R / uspan;
    let up = `<g transform="translate(${W + GAP} 0)">` +
        `<path d="M${UW / 2} ${cy - R}V${cy + R}M${UW / 2 - 10} ${cy}H${UW / 2 + 10}" class="axis"/>` +
        `<text x="2" y="${cy - R + 12}">U</text><text x="2" y="${cy + R - 5}">−${uspan}</text><text x="2" y="${cy - R + 25}">+${uspan}</text>`;
    const xs = {sig: UW / 2 + 18, sys: UW / 2 - 14, gw: UW / 2 + 6, all: UW / 2};
    for (const kind of KINDS) {
        for (const it of shown) {
            if (it.kind !== kind) continue;
            const r = it.r, c = colourOf(it), off = Math.abs(r.d_u) > uspan;
            const x = xs[kind], y = cy - Math.max(-uspan, Math.min(uspan, r.d_u)) * ku, e = Math.max(1, r.sigma_u * ku);
            up += `<g data-k="${it.id}" data-leg="${it.leg}" class="pk-${kind}">` +
                  (off ? arrow(x, y, r.d_u > 0 ? -Math.PI / 2 : Math.PI / 2, c, `pk-${kind}`)
                       : `<path d="M${x} ${Math.max(cy - R, y - e).toFixed(1)}V${Math.min(cy + R, y + e).toFixed(1)}" class="ebar" style="stroke:${c}"/>` +
                         marker(it, x, y)) + `</g>`;
        }
    }
    up += `</g></svg>`;
    // the legend: each entry shows or hides its points, and a hover singles them out
    const legs = [];
    for (const it of sols) if (it.kind !== "sig" && !legs.some(l => l.leg === it.leg)) legs.push(it);
    const legend = `<div class="plegend">` + legs.map(it =>
        `<button class="pchip${hidden.has(it.leg) ? " off" : ""}" data-leg="${it.leg}" title="show or hide; hover to single it out">` +
        `<span class="sw" style="background:${colourOf(it)}"></span>${esc(it.name)}</button>`).join("") + `</div>`;
    const zbar = `<div class="pzoom"><button data-zoom="in" title="zoom in (or the mouse wheel)">+</button>` +
        `<button data-zoom="out" title="zoom out">−</button><button data-zoom="fit" class="${zoom == null ? "on" : ""}" ` +
        `title="fit the array, the constellations and the trail">fit</button></div>`;
    return legend + `<div class="posplots">${svg}${up}</div>${zbar}`;  // svg is closed by up
}

// The survey-in, from the shown set's trail (the array every TTL_S over the last hour): its median
// offset, the standard error from its spread (one independent sample per ~90 s of smoothing),
// and whether it is far enough from the configured site to be worth applying.
const MIN_SURVEY = 120;  // trail samples (30 min at 15 s) before a verdict
function survey(d, set) {
    const hist = set.hist || [], n = hist.length;
    if (n < MIN_SURVEY) return {n};
    const q = (v, p) => { const s = [...v].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
    const col = i => hist.map(p => p[i]);
    const med = [1, 2, 3].map(i => q(col(i), 0.5));
    const neff = n * (d.ttl_s || 15) / 90;
    const se = [1, 2, 3].map(i => (q(col(i), 0.75) - q(col(i), 0.25)) / 1.35 / Math.sqrt(neff));
    const big = Math.hypot(med[0], med[1]) > Math.max(0.5, 3 * Math.hypot(se[0], se[1])) ||
                Math.abs(med[2]) > Math.max(1.0, 3 * se[2]);
    return {n, med, se, big};
}

function surveyNote(d, set, model, corr) {
    const s = survey(d, set), mins = Math.round(s.n * (d.ttl_s || 15) / 60);
    const src = (model ? model.label : "Klobuchar (GPS)") + (corr ? " and " + ORBITS[corr] : "");
    if (!s.med) {
        return `<div class="survey"><b>Survey</b> ${mins} of ${Math.round(MIN_SURVEY * (d.ttl_s || 15) / 60)} min ` +
               `collected (since the viewer started, with ${src}).</div>`;
    }
    const off = `E ${sgn(s.med[0], 2)} ± ${fmt(s.se[0], 2)}, N ${sgn(s.med[1], 2)} ± ${fmt(s.se[1], 2)}, U ${sgn(s.med[2], 2)} ± ${fmt(s.se[2], 2)} m`;
    if (!s.big) {
        return `<div class="survey"><b>Survey</b> (${mins} min, ${src}): ${off}. The configured site matches.</div>`;
    }
    const p = d.paths || {};
    const cmd = `cd ${p.scripts || "<kotekan>/python/scripts"}/gnss && python3 gnss_set_site.py --enu ` +
                `${s.med.map(x => x.toFixed(2)).join(" ")} --yaml ${p.site_yaml || "<broker yaml>"} --restart gnss-obs gnss-sky gnss-viewer`;
    return `<div class="survey new"><b>A new position is available.</b> The last ${mins} min (${src}) put the antenna at ${off} ` +
           `from the configured site. To apply it, from a shell on this host:<code>${esc(cmd)}</code></div>`;
}

// A correction service's satellites waiting for the issue their corrections name: for GPS the
// downloaded BRDC holds a new LNAV issue only 30-80 min after each 2-hour upload.
function waitTag(w) {
    return w && w.waiting.length ? ` <small class="muted">${w.waiting.length} of ${w.named.length} waiting</small>` : "";
}
function waitTip(k, w, none) {
    if (!w || !w.waiting.length) return none ? `${ORBITS[k]} has no correction usable now.` : `${ORBITS[k]}: corrections for ${w ? w.named.length : 0} satellite${w && w.named.length === 1 ? "" : "s"} in view.`;
    return `${ORBITS[k]}'s corrections for ${w.waiting.length} of the ${w.named.length} satellites in view (${w.waiting.join(" ")}) ` +
           `name a broadcast issue not held yet: the downloaded BRDC lags each GPS upload by 30-80 min. ` +
           `They are left out of the ${ORBITS[k]} solution until it arrives.`;
}

// A model button's tooltip: where its coefficients come from, and how it compares with the map.
function ionoTip(r) {
    const age = r.t_coef ? `, decoded ${fmt((Date.now() / 1000 - r.t_coef) / 60, 0)} min ago` : "";
    const src = r.product ? `CODE ${r.product}` : `coefficients from ${r.src || "?"}${age}`;
    const vs = r.vs_map ? `; against the map: median ${sgn(r.vs_map.median_m)} m, rms ${fmt(r.vs_map.rms_m)} m over ${r.vs_map.n} signals` : "";
    return src + vs;
}

// GuoWang over the last minutes as one stationary fit (gnss_pvt.batch_solve on the server): the
// satellites' sweep stands in for satellites at once. Its row sits in the table; this is its note.
function gwNote(b) {
    if (!b) return "";
    const min = fmt((b.window_s || 600) / 60, 0);
    if (b.refused) return `<p class="caveat">GuoWang ${min}-min batch: not solved (${esc(b.refused)}).</p>`;
    return `<p class="caveat"><span class="dag">†</span> GuoWang: one stationary fit over the last ${min} min ` +
           `(${b.n_rows} rows over ${fmt(b.span_s / 60, 0)} min from ${b.n_sats} satellites with their own broadcast ` +
           `orbits), the satellites' sweep standing in for satellites at once. Broadcast orbits and Klobuchar whatever ` +
           `the toggles above say; solved only while the receiver is stationary.` + gwExcluded(b.excluded) + `</p>`;
}

// Codes the batch left out: each one's clock sat off the others' fit through the window. The
// instantaneous GuoWang row leaves them out too.
function gwExcluded(ex) {
    const k = Object.keys(ex || {});
    if (!k.length) return "";
    return ` Left out of both GuoWang rows, each sitting off the others' fit by: ` +
           k.map(c => `${esc(c)} (${ex[c] > 0 ? "+" : ""}${fmt(ex[c], 0)} m)`).join(", ") + ".";
}

function row(it) {
    const r = it.r, c = colourOf(it);
    const exp = (it.kind === "sys" || it.kind === "gw") && it.n_chains
        ? `<button class="pexp" data-exp="${it.sys}" title="${expanded.has(it.sys) ? "hide" : "show"} its chains">${expanded.has(it.sys) ? "▾" : "▸"}</button>`
        : `<span class="pexp"></span>`;
    const name = esc(it.name) + (it.kind === "gw" ? `<span class="dag">†</span>` : "") +
        (r && r.held_s > 2 * (pos.ttl_s || 15) ? `<small class="held" title="no fix for ${fmt(r.held_s / 60, 0)} min: the average held"> held</small>` : "") +
        (it.bcast || it.bcastAll ? `<small class="muted" title="${ORBITS[orbits] || "the service"} corrects none of ${it.bcastAll ? "its signals" : "this signal"}: broadcast orbits and clocks"> broadcast</small>` : "");
    const cells = r ? `<td>${r.n_sats}${r.n_rejected ? `<small> −${r.n_rejected}</small>` : ""}</td>` +
        `<td>${pm(r.d_e, r.sigma_e)}</td><td>${pm(r.d_n, r.sigma_n)}</td><td>${pm(r.d_u, r.sigma_u)}</td>` +
        `<td>${fmt(r.resid_rms_m)}</td><td>${fmt(r.pdop)}</td>`
        : `<td colspan="6" class="muted">${it.kind === "gw" ? "no batch solve (see below)" : "no solution of its own"}</td>`;
    return `<tr data-k="${it.id}" data-leg="${it.leg}" class="pk-${it.kind}${hidden.has(it.leg) ? " off" : ""}">` +
           `<td>${it.kind === "sig" ? "" : exp}<span class="sw" style="${it.kind === "sig" ? `border-color:${c}` : `background:${c}`}"></span>${name}</td>${cells}</tr>`;
}

export function renderPosition(app) {
    const m = $("pos-menu");
    if (!pos || m.hidden) return;
    const d = pos;
    let h = `<div class="hhead"><b>Position</b><span class="sub">self-survey · offset from the configured site</span></div>`;
    if (d.error) {
        m.innerHTML = h + `<p class="muted">The solve failed: ${esc(d.error)}</p>`;
        return;
    }
    const set = chosen(d);
    app.posSet = set;
    const base = ionoSet(d);
    const model = base !== d ? base : null, corr = set !== base ? orbits : null;
    const have = IONO_ORDER.filter(k => d.iono && d.iono[k]);
    if (have.length) {
        h += `<div class="iono-toggle" role="group" aria-label="ionosphere">` +
             `<button data-iono="klob" class="${model ? "" : "on"}" title="GPS's broadcast model, as the observables applied it">Klobuchar (GPS)</button>` +
             have.map(k => `<button data-iono="${k}" class="${model === d.iono[k] ? "on" : ""}" title="${esc(ionoTip(d.iono[k]))}">${esc(d.iono[k].label)}</button>`).join("") +
             `</div>`;
    }
    const wait = base.waiting || {};
    const services = Object.keys(ORBITS).filter(k => base[k] || wait[k]);
    if (services.length) {
        h += `<div class="iono-toggle" role="group" aria-label="orbits and clocks">` +
             `<button data-orbits="brdc" class="${corr ? "" : "on"}">Broadcast orbits</button>` +
             services.map(k => `<button data-orbits="${k}" class="${corr === k ? "on" : ""}${base[k] ? "" : " dis"}" ` +
                               `title="${esc(waitTip(k, wait[k], !base[k]))}">${ORBITS[k]}${waitTag(wait[k])}</button>`).join("") +
             `</div>`;
    }
    if (orbits !== "brdc" && !base[orbits] && wait[orbits]) {
        h += `<p class="caveat">${ORBITS[orbits]}: none of its corrections usable right now; ${esc(waitTip(orbits, wait[orbits], true))} Showing broadcast.</p>`;
    }
    if (set.ema) {
        h += `<div class="iono-toggle" role="group" aria-label="smoothing">` +
             `<button data-smooth="ema" class="${smooth === "ema" ? "on" : ""}" title="each solution averaged over ~${fmt((set.ema_tau_s || 600) / 60, 0)} min, the antenna taken as fixed">Smoothed</button>` +
             `<button data-smooth="now" class="${smooth === "ema" ? "" : "on"}" title="the latest fix">Instant</button></div>`;
    }
    const sols = solutions(set, app, d.gw_batch);
    items = new Map(sols.map(it => [it.id, it]));
    if (!sols.length) {
        m.innerHTML = h + `<p class="muted">No solution: too few satellites with a code residual in the last ${fmt(d.max_age_s, 0)} s.</p>`;
        return;
    }
    h += plot(set, sols);
    h += surveyNote(d, set, model, corr);
    h += `<table class="postab"><tr><th></th><th>sats</th><th>east</th><th>north</th><th>up</th><th>rms</th><th>PDOP</th></tr>`;
    for (const it of sols) if (it.kind !== "sig" || expanded.has(it.sys)) h += row(it);
    h += `</table>`;
    h += gwNote(d.gw_batch);
    // each satellite's post-fit residual against the array solution, worst first
    const sats = (set.sats || []).filter(x => x.post_m != null).sort((a, b) => Math.abs(b.post_m) - Math.abs(a.post_m));
    if (sats.length) {
        h += `<h4>Satellites <span class="muted">post-fit range residual against "All"</span></h4><table class="postab sats">`;
        for (const x of sats) {
            const jb = d.joint && d.joint[x.key];
            h += `<tr><td><a data-selkey="${esc(x.key)}">${esc(x.key)}</a></td><td>${esc(label(app, x.signal))}</td>` +
                 `<td>${fmt(x.el, 0)}°</td><td>${sgn(x.post_m)} m</td>` +
                 `<td class="muted">${x.sd_m != null ? `sd ${fmt(x.sd_m)} · ${x.n} rows` : ""}</td>` +
                 (model ? `<td class="muted" title="this model's slant delay minus GPS Klobuchar's, at this signal">${x.iono_dm != null ? `Δiono ${sgn(x.iono_dm)}` : ""}</td>` : "") +
                 (corr === "has" ? `<td class="muted" title="the HAS correction to this residual: its orbit, clock and code bias in place of the broadcast ones">${x.has_m != null ? `HAS ${sgn(x.has_m)}` : ""}</td>` : "") +
                 (corr === "sbas" ? `<td class="muted" title="the WAAS correction to this residual: its orbit and clock in place of the broadcast ones">${x.sbas_m != null ? `WAAS ${sgn(x.sbas_m)}` : ""}</td>` : "") +
                 `<td class="muted" title="the tracker-fed joint state's bias for this satellite, all bands">${jb ? `joint ${sgn(jb.b_m)} ± ${fmt(jb.sigma_m)}` : ""}</td></tr>`;
        }
        h += `</table>`;
    }
    const prod = model && model.product ? String(model.product) : "";
    const ionoTxt = !model ? `GPS's broadcast Klobuchar ionosphere`
        : prod ? `the ionosphere from CODE's global map (${esc(PRODUCT[prod.slice(7, 10)] || prod.slice(7, 10))}, ${esc(prod.slice(11, 15))} day ${esc(prod.slice(15, 18))}), in place of GPS's Klobuchar`
        : `the ionosphere from ${esc(model.label)}, its coefficients as ${esc(model.src || "")} broadcasts them, in place of GPS's Klobuchar`;
    const orbTxt = corr === "has"
        ? `orbits, clocks and code biases from Galileo HAS on the ${fmt(set.n_corrected, 0)} satellite signals it covers (Galileo, and GPS where HAS has the tracked signal's bias); a signal it corrects none of (marked broadcast) keeps the broadcast orbits and clocks, and one it covers in part keeps only its corrected satellites`
        : corr === "sbas"
        ? `GPS orbits and clocks from WAAS (SBAS L5, sent in test) on the ${fmt(set.n_corrected, 0)} GPS signals it covers, applied to the broadcast issue each names (the downloaded LNAV, by IODC); the other constellations (marked broadcast) keep the broadcast orbits and clocks`
        : `the broadcast orbits and clocks`;
    h += `<p class="note">Single-frequency code, carrier-smoothed over up to ${fmt(d.smooth_s, 0)} s; ${orbTxt}; ${ionoTxt}; Saastamoinen ` +
         `troposphere; one receiver clock per signal; elevation mask ${fmt(d.min_el_deg, 0)}°.` +
         (smooth === "ema" && set.ema ? ` Smoothed: each solution an exponential average over ~${fmt((set.ema_tau_s || 600) / 60, 0)} min ` +
            `for a fixed antenna (a fix more than 20 m or 5σ off is passed over, four in a row restart it), its σ scaled for the fixes ` +
            `averaged (one per ~90 s); a solution with no fix is held up to that long. ` : " ") +
         `GuoWang is solved alone, ` +
         `from the satellites whose own broadcast orbit and clock are decoded. The trail is the last hour of "All".</p>`;
    m.innerHTML = h;
    if (hov) highlight(hov);
}

// The hover: one solution (data-k) or one legend entry (data-leg) singled out across the plot and
// the table, with the others dimmed; over the plot, its numbers in the tooltip at once.
let hov = null;  // {k} or {leg}
function highlight(h) {
    hov = h;
    const m = $("pos-menu");
    m.classList.toggle("phov", !!h);
    for (const el of m.querySelectorAll("[data-k]")) {
        const on = !!h && (h.k ? el.dataset.k === h.k : el.dataset.leg === h.leg);
        el.classList.toggle("hl", on);
    }
}
function tipFor(it, x, y) {
    const t = $("pos-tip");
    if (!it) { t.hidden = true; return; }
    const r = it.r, c = colourOf(it);
    t.innerHTML = `<b style="color:${c}">${esc(it.kind === "gw" ? "GuoWang batch" : it.name)}</b> <span class="muted">${r.n_sats} sats` +
        `${it.kind === "sig" ? " · one chain" : ""}</span><br>E ${sgn(r.d_e, 2)} ± ${fmt(r.sigma_e, 2)} · N ${sgn(r.d_n, 2)} ± ${fmt(r.sigma_n, 2)}` +
        ` · U ${sgn(r.d_u, 2)} ± ${fmt(r.sigma_u, 2)} m`;
    t.hidden = false;
    const b = t.getBoundingClientRect();
    t.style.left = Math.min(window.innerWidth - b.width - 8, x + 14) + "px";
    t.style.top = Math.max(8, y - b.height - 10) + "px";
}

export function wirePosition(app) {
    $("pos-btn").addEventListener("click", e => {
        e.stopPropagation();
        const m = $("pos-menu");
        m.hidden = !m.hidden;
        if (!m.hidden) $("health-menu").hidden = true;
        renderPosition(app);
    });
    $("pos-menu").addEventListener("click", e => {
        e.stopPropagation();
        const x = e.target.closest("[data-exp]");
        if (x) {
            const sy = x.dataset.exp;
            if (expanded.has(sy)) expanded.delete(sy); else expanded.add(sy);
            saveView();
            renderPosition(app);
            return;
        }
        const chip = e.target.closest(".pchip");
        if (chip) {
            const l = chip.dataset.leg;
            if (hidden.has(l)) hidden.delete(l); else hidden.add(l);
            saveView();
            renderPosition(app);
            return;
        }
        const z = e.target.closest("[data-zoom]");
        if (z) {
            const cur = zoom != null ? zoom : fitIdx;
            zoom = z.dataset.zoom === "fit" ? null
                 : Math.max(0, Math.min(SCALES.length - 1, cur + (z.dataset.zoom === "in" ? -1 : 1)));
            renderPosition(app);
            return;
        }
        const b = e.target.closest("[data-iono]");
        if (b) {
            iono = b.dataset.iono;
            try { localStorage.setItem("gnss-sky.pos-iono", iono); } catch (err) { /* no storage */ }
            renderPosition(app);
            return;
        }
        const sm = e.target.closest("[data-smooth]");
        if (sm) {
            smooth = sm.dataset.smooth;
            try { localStorage.setItem("gnss-sky.pos-smooth", smooth); } catch (err) { /* no storage */ }
            renderPosition(app);
            return;
        }
        const o = e.target.closest("[data-orbits]");
        if (o) {
            orbits = o.dataset.orbits;
            try { localStorage.setItem("gnss-sky.pos-orbits", orbits); } catch (err) { /* no storage */ }
            renderPosition(app);
            return;
        }
        const a = e.target.closest("[data-selkey]");
        if (!a) return;
        const s = app.sats.find(x => x.liveKey === a.dataset.selkey || x.key === a.dataset.selkey);
        if (s) app.select(s);
    });
    const tip = document.createElement("div");
    tip.id = "pos-tip";
    tip.className = "ptip";
    tip.hidden = true;
    document.body.appendChild(tip);
    $("pos-menu").addEventListener("mouseover", e => {
        const k = e.target.closest("[data-k]"), chip = e.target.closest(".pchip");
        highlight(k ? {k: k.dataset.k} : chip ? {leg: chip.dataset.leg} : null);
    });
    $("pos-menu").addEventListener("mousemove", e => {
        const g = e.target.closest(".posplot [data-k]");
        tipFor(g ? items.get(g.dataset.k) : null, e.clientX, e.clientY);
    });
    $("pos-menu").addEventListener("mouseleave", () => { highlight(null); tipFor(null); });
    $("pos-menu").addEventListener("wheel", e => {
        if (!e.target.closest(".posplots")) return;
        e.preventDefault();
        const cur = zoom != null ? zoom : fitIdx;
        zoom = Math.max(0, Math.min(SCALES.length - 1, cur + (e.deltaY < 0 ? -1 : 1)));
        renderPosition(app);
    }, {passive: false});
    document.addEventListener("click", () => { $("pos-menu").hidden = true; });
    fetchPosition(app);
    setInterval(() => fetchPosition(app), 15000);
}
