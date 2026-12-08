// The message pane: what one nav row has decoded, as a table of quantities and values. Opened
// by clicking a nav row in a satellite's card, refreshed every 2 s while open; a value that
// changed since the last refresh flashes.

import {NAV, broadcasts, matchNav} from "./catalog.js";

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const ago = s => s == null ? "–" : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min`
                                          : `${(s / 3600).toFixed(1)} h`;

const ORBIT = "Orbit", CLOCK = "Clock", REF = "Reference times and issue", STATE = "Health and identity";
// Field names across the decoders, normalised (lower case, no underscores) -> [symbol, unit,
// group, kind]. kind "angle" also shows degrees; "gpst" (continuous GPS seconds) shows UTC.
const FIELDS = {
    sqrta: ["√A", "m½", ORBIT], aref: ["A_ref", "m", ORBIT], da: ["ΔA", "m", ORBIT], adot: ["dA/dt", "m/s", ORBIT],
    e: ["e", "", ORBIT], ecc: ["e", "", ORBIT],
    i0: ["i₀", "rad", ORBIT, "angle"], m0: ["M₀", "rad", ORBIT, "angle"], di: ["Δi (from the shell's i)", "rad", ORBIT],
    omega0: ["Ω₀", "rad", ORBIT, "angle"], omega: ["ω", "rad", ORBIT, "angle"],
    omegadot: ["dΩ/dt", "rad/s", ORBIT], domegadot: ["ΔdΩ/dt", "rad/s", ORBIT],
    idot: ["di/dt", "rad/s", ORBIT], i0dot: ["di/dt", "rad/s", ORBIT],
    dn: ["Δn", "rad/s", ORBIT], dn0: ["Δn₀", "rad/s", ORBIT], dn0dot: ["dΔn₀/dt", "rad/s²", ORBIT],
    cuc: ["C_uc", "rad", ORBIT], cus: ["C_us", "rad", ORBIT], cic: ["C_ic", "rad", ORBIT], cis: ["C_is", "rad", ORBIT],
    crc: ["C_rc", "m", ORBIT], crs: ["C_rs", "m", ORBIT],
    af0: ["a_f0", "s", CLOCK], af1: ["a_f1", "s/s", CLOCK], af2: ["a_f2", "s/s²", CLOCK],
    tgd: ["T_GD", "s", CLOCK], tgd2: ["T_GD2", "s", CLOCK], dtau: ["Δτ_n", "s", CLOCK],
    toe: ["t_oe", "s of week", REF], t0e: ["t_oe", "s of week", REF], toesow: ["t_oe", "s of week", REF],
    toe2: ["t_oe (message 11)", "s of week", REF], toc: ["t_oc", "s of week", REF], t0c: ["t_oc", "s of week", REF],
    top: ["t_op", "s of week", REF], toegpst: ["t_oe", "UTC", REF, "gpst"], tocgpst: ["t_oc", "UTC", REF, "gpst"],
    toeunix: ["t_oe", "UTC", REF, "unix"], tunix: ["decoded at", "UTC", REF, "unix"],
    wn: ["week", "", REF], week: ["week", "", REF], sow: ["second of week", "s", REF],
    iode: ["IODE", "", REF], iodc: ["IODC", "", REF], iodnav: ["IODnav", "", REF],
    tb: ["t_b", "× 15 min, Moscow day", REF], frametime: ["t_k", "s of day", REF],
    toccount: ["t_oc count", "", REF], issuetag: ["issue tag", "", REF],
    issuetoe: ["issue t_oe", "BDT s of week", REF],
    // negative while t_oe is still ahead: GPS puts t_oe mid-fit, ~90 min (CNAV) or 2 h (LNAV) after
    // a data set first goes out, so it counts up through zero
    ephages: ["now − t_oe", "s (negative: t_oe ahead)", REF],
    health: ["health", "", STATE], sattype: ["satellite type", "", STATE], accuracy: ["accuracy index", "", STATE],
    slot: ["orbital slot", "", STATE], age: ["E_n, age of data", "days", STATE], mod: ["M, modification", "", STATE],
    k: ["frequency channel k", "", STATE], sender: ["sender ID", "", STATE], nerr: ["symbols corrected", "", STATE],
    dposm: ["vs BRDC, position", "m", STATE], dclkns: ["vs BRDC, clock", "ns", STATE],
};
const HIDE = new Set(["sys", "prn", "iodconsistent", "code", "eph"]);
const VEC = {pos: ["x", "y", "z", "m"], vel: ["vx", "vy", "vz", "m/s"], acc: ["ax (lunisolar)", "ay (lunisolar)", "az (lunisolar)", "m/s²"]};
// Fields the CSK relay does not carry (its parser sets them to 0).
const RELAY_ABSENT = new Set(["crs", "crc", "cis", "cic", "dn", "idot", "omegadot", "af2"]);
const norm = k => k.toLowerCase().replace(/_/g, "");

function num(x) {
    if (typeof x === "boolean") return x ? "yes" : "no";
    if (typeof x !== "number") return esc(Array.isArray(x) ? x.join(", ") : x);
    if (x === 0) return "0";
    const a = Math.abs(x);
    if (Number.isInteger(x) && a < 1e12) return String(x);
    if (a >= 1e6 || a < 1e-3) return x.toExponential(9);
    return x.toPrecision(10).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
}
// UTC time of day, with the date when it is not today's.
const utc = t => {
    const s = new Date(t * 1000).toISOString();
    return s.slice(0, 10) === new Date().toISOString().slice(0, 10) ? s.slice(11, 19) : s.slice(0, 10) + " " + s.slice(11, 19);
};

// One field -> {group, label, unit, html, raw}.
// GuoWang's third-order harmonics (Cus3 ... Crc3) sit with the second-order ones.
function info(key) {
    const k = norm(key), m = /^c(us|uc|is|ic|rs|rc)3$/.exec(k);
    if (m) return [`C_${m[1]}3`, m[1][0] === "r" ? "m" : "rad", ORBIT];
    return FIELDS[k];
}

function field(key, v, prefix = "") {
    const f = info(key);
    let html = num(v);
    if (f && typeof v === "number" && f[3] === "angle") html += ` <small>${(v * 180 / Math.PI).toFixed(6)}°</small>`;
    if (f && typeof v === "number" && f[3] === "gpst") html = utc(v + 315964800 - 18);
    if (f && typeof v === "number" && f[3] === "unix") html = utc(v);
    return {group: f ? f[2] : "Other fields", label: prefix + (f ? f[0] : key), name: key,
            unit: f ? f[1] : "", html, raw: JSON.stringify(v)};
}

function fields(obj, prefix = "") {
    const out = [];
    for (const [k, v] of Object.entries(obj || {})) {
        if (HIDE.has(norm(k)) || k.startsWith("_") || v == null) continue;
        if (VEC[k] && Array.isArray(v)) {
            v.forEach((x, i) => out.push(Object.assign(field(k, x, prefix), {group: ORBIT, label: prefix + VEC[k][i],
                name: k + i, unit: VEC[k][3]})));
            continue;
        }
        if (typeof v === "object" && !Array.isArray(v)) continue;
        out.push(field(k, v, prefix));
    }
    return out;
}

// cx = {old, cur}: each value as last drawn, and as drawn now (keyed by path and name).
function table(title, rows, cx, path, wide = false) {
    if (!rows.length) return "";
    return `<section class="pgrp${wide ? " wide" : ""}"><h4>${esc(title)}</h4><table>${rows.map(r => {
        const id = path + "/" + r.name;
        const chg = cx.old[id] !== undefined && cx.old[id] !== r.raw;
        cx.cur[id] = r.raw;
        return `<tr class="${chg ? "chg" : ""}"><th title="${esc(r.name)}">${esc(r.label)}</th>` +
               `<td>${r.html}</td><td class="unit">${esc(r.unit)}</td></tr>`;
    }).join("")}</table></section>`;
}

function grouped(rows, cx, path, order) {
    const by = {};
    for (const r of rows) (by[r.group] = by[r.group] || []).push(r);
    return (order || [ORBIT, CLOCK, REF, STATE, "Other fields"]).map(g => table(g, by[g] || [], cx, path + g)).join("");
}

// The decoder's messages: an index (type, what it carries, count, age), then each type's own
// fields as the decoder read them from the newest one (nav_fields): [count, time, title, rows].
function messages(msgs, now, cx) {
    const entries = Object.entries(msgs || {}).sort((a, b) => {
        const na = +a[0].replace(/\D+/g, " ").trim().split(" ")[0], nb = +b[0].replace(/\D+/g, " ").trim().split(" ")[0];
        return na - nb || a[0].localeCompare(b[0]);
    });
    if (!entries.length) return "";
    const index = entries.map(([k, [n, t, title]]) => ({name: k, label: k, unit: "",
        html: [title ? esc(title) : "", n != null ? `${n}×` : "", t ? `${ago(now - t)} ago` : ""].filter(Boolean).join(" · ") || "–",
        raw: JSON.stringify([n, t])}));
    let h = table("Messages decoded, newest of each type", index, cx, "msgs", true);
    for (const [k, [, t, title, rows]] of entries) {
        if (!rows || !rows.length) continue;
        const fr = rows.map(([label, v, unit]) => ({name: label, label, unit: unit || "", html: num(v), raw: JSON.stringify(v)}));
        h += table(`${k}${title ? " · " + title : ""}${t ? " · " + ago(now - t) + " ago" : ""}`, fr, cx, "m/" + k);
    }
    return h;
}

// ---- open, refresh, draw ------------------------------------------------------------------------

// A satellite by its key (G28, E04) or its live key (W1425 for a GuoWang code).
const satBy = (app, key) => app.sats.find(s => s.key === key) || app.sats.find(s => s.liveKey === key);
const fresh = n => n.prog ? n.prog.ev.length > 0 : !!n.synced && n.last_s != null && n.last_s < 120;
const satTitle = sat => sat.sys === "W" ? (sat.name || "").replace(/^HULIANWANG\s+/, "") : sat.key;

export function openPayload(app, sat, id) {
    if (!sat || !sat.liveKey) return;
    const reopen = !app.payload;
    app.payload = {sat, id, data: null, prev: {}, menu: null};
    $("payload").hidden = false;
    renderPayload(app);
    fetchPayload(app);
    if (reopen && app.resizeSky) app.resizeSky();
}

export function closePayload(app) {
    app.payload = null;
    app.highlight = null;
    $("payload").hidden = true;
    if (app.resizeSky) app.resizeSky();
}

// The satellite's other messages, and the other satellites sending this one.
function menus(app, p, live) {
    if (p.menu === "type") {
        const bc = broadcasts(p.sat);
        const items = Object.entries((live && live.nav) || {}).map(([id, n]) => {
            const m = NAV[id] || {name: id}, sig = matchNav(bc.signals, id);
            return `<button data-pick-type="${esc(id)}" class="${id === p.id ? "on" : ""}">${esc(m.name)}` +
                   `${sig ? ` <span class="muted">on ${esc(sig.name)}</span>` : ""}${fresh(n) ? "" : ` <span class="muted">· quiet</span>`}</button>`;
        });
        return `<div class="pmenu">${items.join("") || `<span class="muted small">nothing else decoded</span>`}</div>`;
    }
    if (p.menu === "sat") {
        const rows = [];
        for (const [key, v] of Object.entries((app.state && app.state.sats) || {})) {
            const n = v.nav && v.nav[p.id];
            const sat = n && satBy(app, key);
            if (!sat) continue;
            rows.push([satTitle(sat), key, fresh(n), n.eph]);
        }
        rows.sort((a, b) => (b[2] - a[2]) || a[0].localeCompare(b[0], undefined, {numeric: true}));
        const items = rows.map(([t, key, f, eph]) =>
            `<button data-pick-sat="${esc(key)}" class="${key === p.sat.liveKey ? "on" : ""}${f ? "" : " quiet"}">${esc(t)}` +
            `<span class="muted"> · ${f ? "decoding" : "quiet"}${eph ? " · ephemeris" : ""}</span></button>`);
        return `<div class="pmenu sats">${items.join("") || `<span class="muted small">no other satellite</span>`}</div>`;
    }
    return "";
}

export function wirePayload(app) {
    const el = $("payload"), inner = $("payload-in");
    inner.addEventListener("click", e => {
        const p = app.payload;
        if (!p) return;
        const t = e.target.closest("[data-menu],[data-pick-type],[data-pick-sat],[data-selkey],#payload-close");
        if (!t) {
            if (p.menu) { p.menu = null; renderPayload(app); }
            return;
        }
        if (t.id === "payload-close") return closePayload(app);
        if (t.dataset.menu) { p.menu = p.menu === t.dataset.menu ? null : t.dataset.menu; return renderPayload(app); }
        if (t.dataset.pickType) return openPayload(app, p.sat, t.dataset.pickType);
        const sat = satBy(app, t.dataset.pickSat || t.dataset.selkey);
        if (sat) { app.highlight = null; app.select(sat); }
    });
    inner.addEventListener("mouseover", e => {
        const t = e.target.closest("[data-selkey],[data-pick-sat]");
        app.highlight = t ? satBy(app, t.dataset.selkey || t.dataset.pickSat) : null;
    });
    inner.addEventListener("mouseleave", () => { app.highlight = null; });
    // drag the top edge to resize; the height is remembered in this browser
    try {
        const h = +localStorage.getItem("gnss-sky.payload-h");
        if (h) el.style.height = h + "px";
    } catch (e) { /* no storage */ }
    const grip = el.querySelector(".pgrip");
    grip.addEventListener("pointerdown", e => {
        e.preventDefault();
        grip.setPointerCapture(e.pointerId);
        const y0 = e.clientY, h0 = el.offsetHeight;
        const move = ev => {
            const h = Math.max(140, Math.min(window.innerHeight * 0.75, h0 + (y0 - ev.clientY)));
            el.style.height = h + "px";
            if (app.resizeSky) app.resizeSky();
        };
        const up = () => {
            grip.removeEventListener("pointermove", move);
            grip.removeEventListener("pointerup", up);
            try { localStorage.setItem("gnss-sky.payload-h", String(el.offsetHeight)); } catch (e) { /* no storage */ }
        };
        grip.addEventListener("pointermove", move);
        grip.addEventListener("pointerup", up);
    });
}

export async function fetchPayload(app) {
    const p = app.payload;
    if (!p || !app.live) return;
    try {
        const r = await fetch(`api/payload?key=${encodeURIComponent(p.sat.liveKey)}&signal=${encodeURIComponent(p.id)}`);
        const d = await r.json();
        if (app.payload !== p) return;
        p.data = d;
        renderPayload(app);
    } catch (e) { /* keep the last */ }
}

export function renderPayload(app) {
    const p = app.payload, el = $("payload"), inner = $("payload-in");
    if (!p) { el.hidden = true; return; }
    const live = app.state && app.state.sats ? app.state.sats[p.sat.liveKey] : null;
    const d = p.data || {};
    const m = NAV[p.id] || {name: p.id};
    const now = app.now();
    const title = p.sat.sys === "W" ? (p.sat.name || "").replace(/^HULIANWANG\s+/, "") : p.sat.key;
    const track = {old: p.prev, cur: {}};
    let body = "";
    const sub = d.t ? `updated ${ago(now - d.t)} ago` : p.data ? "nothing decoded yet" : "loading";
    if (p.id === "GW_CSK") {
        body += grouped(fields(d.header || {}), track, "hdr", [REF, STATE, "Other fields"]);
        (d.records || []).forEach((rec, i) => {
            const head = fields({toe_unix: rec.toe_unix, dpos_m: rec.dpos_m, dclk_ns: rec.dclk_ns});
            const key = `${rec.sys}${String(rec.prn).padStart(2, "0")}`;
            const name = `Relayed ${key}`;
            body += `<p class="relay"><a data-selkey="${esc(key)}" title="select ${esc(key)}">${esc(key)}</a> <span class="muted">relayed by this satellite: its orbit and clock as broadcast to GuoWang users</span></p>`;
            body += table(`${name}: check`, head, track, "rec" + i + "c");
            const carried = fields(rec.eph).filter(r => !RELAY_ABSENT.has(norm(r.name)));
            body += table(`${name}: orbit`, carried.filter(r => r.group === ORBIT), track, "rec" + i + "o");
            body += table(`${name}: clock`, carried.filter(r => r.group === CLOCK), track, "rec" + i + "k");
        });
        if (d.header && !(d.records || []).length)
            body += `<p class="muted small">This sender's newest message relays no GNSS records (fill, or none in 10 min).</p>`;
        if (d.counts_10min) body += table("Messages, last 10 min", fields(d.counts_10min), track, "cnt");
    } else if (p.id === "GW_1202") {
        body += d.words ? grouped(fields(d.words), track, "w")
            : `<p class="muted small">No issue complete yet: its four pages arrive within 12 s of lock.</p>`;
        body += messages(d.msgs, now, track);
    } else {
        if (d.eph) body += grouped(fields(Object.assign({}, d.eph, {eph_age_s: d.eph_age_s})), track, "e");
        else if (p.data) body += `<p class="muted small">No current ephemeris from this satellite's own messages.</p>`;
        body += messages(d.msgs, now, track);
        if (d.health) body += table("Decoder", fields(d.health), track, "h");
    }
    if (p.data) p.prev = track.cur;
    const sig = matchNav(broadcasts(p.sat).signals, p.id);
    inner.innerHTML = `<header><div><h3>
          <button class="pdrop" data-menu="type" title="this satellite's other messages">${esc(m.name)}${sig ? ` <span class="muted">on ${esc(sig.name)}</span>` : ""} ▾</button>
          <span class="muted">·</span>
          <button class="pdrop" data-menu="sat" title="other satellites sending ${esc(m.name)}">${esc(title)} ▾</button></h3>
          ${menus(app, p, live)}
          <div class="sub">${esc(m.what || "")}</div></div>
          <span class="sub">${esc(sub)}</span><button id="payload-close" aria-label="close">×</button></header>
        <div class="pbody">${body || `<p class="muted small">${p.data ? "Nothing decoded yet." : "Loading…"}</p>`}</div>`;
}
