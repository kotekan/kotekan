// GNSS sky viewer: orbits propagated here, the receiver's state streamed from the server.

import {observer, makeSat, look, updateTrack, ecfFromLook, lookEcf} from "./orbit.js";
import {SYSTEMS, SYS_ORDER, PLACES, sbasService} from "./catalog.js";
import {SkyView} from "./sky.js";
import * as UI from "./ui.js";
import {openPayload, closePayload, fetchPayload, renderPayload, wirePayload} from "./payload.js";
import {wireHealth} from "./health.js";
import {wirePosition} from "./position.js";

const $ = id => document.getElementById(id);
const PREFS = "gnss_sky_prefs_v1";
const SPEEDS = [1, 60, 600, 3600];

const app = {
    cfg: {chains: []}, site: null, obs: null,
    sats: [], byKey: {}, state: null, arcs: {}, detail: null,
    clockOff: 0, live: true, playing: true, speed: 1, simT0: 0, wall0: 0,
    vis: Object.fromEntries(SYS_ORDER.map(s => [s, true])),
    showTracks: true, relaySeen: null, relayAt: {}, selected: null,
    // Layers menu: what the sky draws besides the satellites (tracks is showTracks)
    // show: which satellites the sky draws by lock (live only): "all", "locked" or "unlocked"
    layers: {nav: true, ephq: false, packet: true, relays: false, odd: true, horizon: true, show: "all"},
    selectedLive: null, hovered: null,
    upCount: {}, gwName: {}, gwMatch: {}, gwPasses: {}, geo: {}, demo: null, rxSite: null,
    lastCoarse: 0, lastCoarseT: 0,
    horizon: null,  // the measured horizon (api/horizon), or null
};

try {
    const p = JSON.parse(localStorage.getItem(PREFS)) || {};
    Object.assign(app.vis, p.vis || {});
    if (p.showTracks != null) app.showTracks = p.showTracks;
    Object.assign(app.layers, p.layers || {});
} catch (e) { /* storage unavailable */ }
function savePrefs() {
    try { localStorage.setItem(PREFS, JSON.stringify({vis: app.vis, showTracks: app.showTracks, layers: app.layers})); }
    catch (e) { /* storage unavailable */ }
}

app.now = () => Date.now() / 1000 + app.clockOff;
app.simTime = () => app.live ? app.now()
    : app.simT0 + (app.playing ? (performance.now() - app.wall0) / 1000 * app.speed : 0);
function setSim(t, {live = false, playing = app.playing, speed = app.speed} = {}) {
    app.live = live;
    app.playing = playing;
    app.speed = speed;
    app.simT0 = t;
    app.wall0 = performance.now();
    app.lastCoarse = 0;
    document.body.classList.toggle("replay", !live);
    syncTimebar();
    if (app.state) UI.renderSystems(app);
}
// The SBAS GEOs, and GuoWang codes no catalogued satellite carries: the receiver's az/el, or in
// demo mode the same GEO seen from the chosen site.
app.fixedPos = sat => {
    if (app.demo) return app.geo[sat.key] ? lookEcf(app.geo[sat.key], app.obs) : null;
    const p = app.state && (sat.sys === "W" ? (app.state.gw_pos || {}) : app.state.fixed)[sat.key];
    return p ? {az: p[0], el: p[1], range: null} : null;
};

// Demo mode: the sky from another site, without the receiver's overlay. null returns to the
// receiver's site.
function setSite(place) {
    app.demo = place && !(app.rxSite && place.rx) ? place : null;
    const site = app.demo || app.rxSite;
    if (!site) return;
    app.obs = observer(site);
    for (const s of app.sats) s.track = null;
    app.lastCoarse = 0;
    app.detail = null;
    $("site-name").textContent = app.demo ? app.demo.name : "Receiver";
    document.body.classList.toggle("demo", !!app.demo);
    setStatus(app.state && app.state.ok ? "live" : "no receiver", app.state && app.state.ok);
    if (app.state || app.demo) UI.renderSystems(app);
    if (app.selected) UI.renderCard(app);
}

// The Layers menu: what the sky draws on and around the satellites. It stays open while toggled.
const LAYERS = [
    ["tracks", "Tracks", "each satellite's path across the sky"],
    ["nav", "Nav decoding", "a ring ripples from a satellite whose nav message is decoding"],
    ["ephq", "Ephemeris quality", "a diamond before each label: green, broadcast or its own ephemeris (dead-reckonable); orange, TLE or almanac only; hollow, none"],
    ["packet", "Relay packet", "with a GuoWang satellite selected, a dashed ring on each satellite in its newest relay packet"],
    ["relays", "Relay arrivals", "a badge pops on a satellite each time any GuoWang satellite relays its orbit and clock (a selected one's always do)"],
    ["odd", "Exceptions", "a ✱ badge on satellites that are exceptions in their constellation: test satellites, spares, ones outside the service"],
    ["horizon", "Horizon", "the measured horizon, where satellites set behind the hills: this antenna's solid, with the ground and the weakened sky just above it shaded; the other antenna's dashed (receiver site only)"],
];
// Which satellites the sky draws, by the receiver's lock (live only; the selected one always).
const SHOW = [
    ["all", "All satellites", "every satellite above the horizon"],
    ["locked", "Locked only", "the satellites the receiver has locked on any signal"],
    ["unlocked", "Unlocked only", "the satellites above the horizon with no lock on any signal: what is not tracking"],
];
function layersMenu() {
    const m = $("layers-menu");
    if (!m.hidden) { m.hidden = true; return; }
    $("site-menu").hidden = true;
    // Without data decoding (cfg.nav false) the Nav decoding ring never fires.
    // Without a measured horizon (server --horizon) the Horizon layer draws nothing.
    const layers = LAYERS.filter(([k]) => (k !== "nav" || app.cfg.nav !== false) && (k !== "horizon" || app.horizon));
    m.innerHTML = SHOW.map(([k, name, tip]) =>
        `<button data-show="${k}" class="${app.layers.show === k ? "on" : ""}"><span class="chk"></span>${name}<small>${tip}</small></button>`
    ).join("") + `<div class="sep"></div>` + layers.map(([k, name, tip]) => {
        const on = k === "tracks" ? app.showTracks : app.layers[k];
        return `<button data-layer="${k}" class="${on ? "on" : ""}"><span class="chk"></span>${name}<small>${tip}</small></button>`;
    }).join("");
    m.hidden = false;
}

function siteMenu() {
    const m = $("site-menu");
    if (!m.hidden) { m.hidden = true; return; }
    const cur = app.demo ? app.demo.name : "Receiver";
    let h = app.rxSite ? `<button data-i="rx" class="${cur === "Receiver" ? "on" : ""}">Receiver site` +
                         `<small>live lock and decode data</small></button><div class="sep"></div>` : "";
    h += PLACES.map((p, i) => `<button data-i="${i}" class="${cur === p.name ? "on" : ""}">${p.name}</button>`).join("");
    if (navigator.geolocation && window.isSecureContext) h += `<div class="sep"></div><button data-i="me">My location</button>`;
    m.innerHTML = h;
    m.hidden = false;
}
app.select = sat => {
    // The message pane follows the selection to a satellite that sends the same message.
    if (app.payload && app.payload.sat !== sat) {
        const live = sat && sat.liveKey && app.state ? app.state.sats[sat.liveKey] : null;
        if (live && live.nav && live.nav[app.payload.id]) openPayload(app, sat, app.payload.id);
        else closePayload(app);
    }
    app.selected = sat;
    app.selectedLive = sat ? sat.liveKey : null;
    app.detail = null;
    app.bits = null;
    document.body.classList.toggle("card-open", !!sat);
    UI.renderCard(app);
    sky.resize();
    if (sat) fetchDetail();
    if (app.state) UI.renderSystems(app);
};

window.gnssSky = app;   // for the console

const sky = new SkyView($("sky"));
sky.layout = () => {
    const wide = window.innerWidth >= 900;
    // the open message pane takes the space under the dome
    const pane = $("payload"), pb = pane && !pane.hidden ? pane.offsetHeight + 8 : 0;
    const top = $("top").offsetHeight + 8, bot = $("timebar").offsetHeight + 8 + pb;
    if (!wide) return {l: 0, r: 0, t: top, b: bot + (document.body.classList.contains("card-open") || pb ? 0 : 56)};
    return {l: $("side").offsetWidth + 16, r: document.body.classList.contains("card-open") ? $("card").offsetWidth + 16 : 0,
            t: top, b: bot};
};
app.resizeSky = () => sky.resize();

// ---- data -------------------------------------------------------------------------------------

async function getJSON(path) {
    const r = await fetch(path, {cache: "no-store"});
    if (!r.ok) throw new Error(path + " " + r.status);
    return r.json();
}

async function loadElements() {
    const doc = await getJSON("api/elements");
    const sel = app.selected && app.selected.key;
    app.sats = doc.sats.map(makeSat);
    for (const s of app.sats) {
        s.liveKey = s.sys === "W" ? null : s.key;
        s.label = s.sys === "W" ? s.name.replace(/^HULIANWANG\s+/, "").replace("DIGUI-", "DG")
            : s.sys === "X" ? "CS" + String(s.catnum).slice(-2) : s.key;
        // off every operational shell (the server's on_station): still raising its orbit
        s.raising = s.on_station === false;
        s.libSilent = s.silent || null;
    }
    applyGwPasses();
    addFixed();
    app.byKey = Object.fromEntries(app.sats.map(s => [s.key, s]));
    if (sel) app.selected = app.byKey[sel] || null;
    app.lastCoarse = 0;
}

// The SBAS GEOs, and QZSS satellites without published elements (QZS-7), carry no elements: their
// az/el comes with the live state.
const QZSS_NAMES = {201: "QZS-7 (MICHIBIKI-7)"};
function addFixed() {
    if (!app.state) return;
    for (const key of Object.keys(app.state.fixed || {})) {
        if (app.sats.some(s => s.key === key)) continue;
        const sys = key[0], prn = parseInt(key.slice(1), 10);
        const name = sys === "S" ? sbasService(prn) : QZSS_NAMES[prn] || "QZSS PRN " + prn;
        const s = {key, sys, prn, name, orbit: "GEO", fixed: true,
                   liveKey: key, label: key, elements: null, track: null};
        app.sats.push(s);
        app.byKey[key] = s;
    }
}

function connect() {
    const es = new EventSource("api/stream");
    es.onmessage = ev => {
        const st = JSON.parse(ev.data);
        const off = st.t - Date.now() / 1000;
        // Each state arrives some transit time after the server stamped it, so the largest offset
        // seen is the truest; it relaxes slowly so a clock step is followed.
        app.clockOff = app.state ? Math.max(app.clockOff - 0.001, off) : off;
        const first = !app.state;
        app.state = st;
        noteRelays(st);
        if (first || Object.keys(st.fixed || {}).some(k => !app.byKey[k])) addFixed();
        if (app.rxSite) for (const [k, p] of Object.entries(st.fixed || {}))
            app.geo[k] = ecfFromLook(app.rxSite, p[0], p[1]);
        if (!app.demo) matchGuoWang();
        UI.renderSystems(app);
        if (app.selected) UI.renderCard(app);
        setStatus(st.ok ? "live" : "no receiver", st.ok);
    };
    es.onerror = () => setStatus("reconnecting", false);
}

// GuoWang relays (the state's "relays": {code: {t, last, seen: {sat key: t_unix}}}): the
// satellites in the selected sender's newest packet carry a dashed ring, and a satellite's badge
// pops each time a relayed record for it arrives from the selected sender, or from any sender
// with the Relay arrivals layer on.
const BADGE_MS = 1500;
const relayCode = s => s && s.sys === "W" && s.liveKey ? String(parseInt(s.liveKey.slice(1), 10)) : null;
function noteRelays(st) {
    const seen = app.relaySeen, sel = relayCode(app.selected), wall = performance.now();
    app.relaySeen = {};
    for (const [code, rel] of Object.entries(st.relays || {})) {
        for (const [key, t] of Object.entries(rel.seen || {})) {
            const id = code + ":" + key;
            app.relaySeen[id] = t;
            if (seen && t > (seen[id] || 0) && (app.layers.relays || code === sel)) app.relayAt[key] = wall;
        }
    }
}
function badgePhase(key, wall) {
    const t0 = app.relayAt[key];
    if (t0 == null) return null;
    const ph = (wall - t0) / BADGE_MS;
    if (ph < 1) return ph;
    delete app.relayAt[key];
    return null;
}

// A GuoWang code is shared by satellites far apart. Each live code the broker places goes to the
// satellite carrying it that sits nearest that position; each other live code to the highest
// satellite carrying it not already taken; and a placed code that no catalogued satellite carries
// near there is shown on its own at the broker's position, so every placed row can be selected.
function matchGuoWang() {
    const st = app.state, t = app.now();
    const pos = st.gw_pos || {};
    const match = {}, taken = new Set();
    for (const [key, p] of Object.entries(pos)) {
        if (!st.sats[key]) continue;
        const code = parseInt(key.slice(1), 10);
        let best = null, bd = 15;
        for (const s of app.sats) {
            if (s.sys !== "W" || s.fixed || !s.codes.includes(code)) continue;
            const q = look(s, t, app.obs);
            if (!q) continue;
            const daz = ((q.az - p[0] + 540) % 360) - 180;
            const d = Math.hypot(daz * Math.cos(p[1] * Math.PI / 180), q.el - p[1]);
            if (d < bd) { bd = d; best = s; }
        }
        if (best) { match[best.key] = key; taken.add(best.key); }
    }
    for (const key of Object.keys(st.sats)) {
        if (key[0] !== "W" || pos[key]) continue;
        const code = parseInt(key.slice(1), 10);
        let best = null, be = -Infinity;
        for (const s of app.sats) {
            if (s.sys !== "W" || s.fixed || taken.has(s.key) || !s.codes.includes(code)) continue;
            const q = look(s, t, app.obs);
            if (q && q.el > be) { be = q.el; best = s; }
        }
        if (best) { match[best.key] = key; taken.add(best.key); }
    }
    const matched = new Set(Object.values(match));
    for (const key of Object.keys(pos)) {
        if (!st.sats[key] || matched.has(key) || app.byKey[key]) continue;
        const s = {key, sys: "W", prn: parseInt(key.slice(1), 10), codes: [],
                   name: "GuoWang code " + key.slice(1), orbit: "LEO", fixed: true,
                   liveKey: key, label: key, elements: null, track: null};
        app.sats.push(s);
        app.byKey[key] = s;
    }
    app.gwName = {};
    app.gwSilent = {};
    for (const s of app.sats) {
        if (s.sys !== "W" || s.fixed) continue;
        s.liveKey = match[s.key] || null;
        if (s.liveKey) app.gwName[s.liveKey] = s.label;
        if (s.liveKey && s.silent) app.gwSilent[s.liveKey] = true;
    }
}

async function fetchDetail() {
    const sat = app.selected;
    if (!sat || app.demo) return;
    const key = sat.liveKey || sat.key;
    try {
        const d = await getJSON("api/sat?key=" + encodeURIComponent(key) + (sat.catnum ? "&cat=" + sat.catnum : ""));
        if (app.selected === sat) { app.detail = d; UI.renderCard(app); }
    } catch (e) { /* keep the last */ }
}

// The selected satellite's newest symbols, polled each second while its card is open. Each
// signal keeps BITS_KEEP_S of symbols across polls, by their own time, and scrolls on its newest
// symbol's time (off: that time less the local clock, smoothed) rather than the page clock, so
// a late poll or a clock offset leaves no gap: the strip runs BITS_LAG_S behind the newest symbol.
const BITS_KEEP_S = 8, BITS_LAG_S = 1.5;
async function fetchBits() {
    const sat = app.selected;
    if (!sat || !sat.liveKey || !app.live) { app.bits = null; return; }
    try {
        const rows = await getJSON("api/bits?key=" + encodeURIComponent(sat.liveKey));
        if (app.selected !== sat) return;
        if (app.bitsSat !== sat || !app.bits) app.bits = {};
        app.bitsSat = sat;
        const wall = performance.now() / 1000;
        for (const b of rows) {
            if (!b.i || !b.i.length) continue;
            const t = b.i.map(i => b.t0 + i * b.dt);
            const tEnd = t[t.length - 1];
            const prev = app.bits[b.signal];
            const offNew = tEnd - wall;
            const off = prev && Math.abs(offNew - prev.off) < 2 ? prev.off + 0.2 * (offNew - prev.off) : offNew;
            const keep = [];
            if (prev) {
                for (let k = 0; k < prev.t.length; k++)
                    if (prev.t[k] < t[0] - b.dt / 2 && prev.t[k] > tEnd - BITS_KEEP_S) keep.push(k);
            }
            const pick = (name, f) => (prev ? keep.map(k => prev[name][k]) : []).concat(f);
            app.bits[b.signal] = {
                kind: b.kind || "bits", dt: b.dt, off, snr: b.snr, lag: BITS_LAG_S,
                t: pick("t", t),
                s: pick("s", b.s || b.v.map(() => 1)),
                a: pick("a", b.kind === "csk"
                    ? b.db.map(d => Math.max(0.25, Math.min(1, (d - 4) / 8)))
                    : b.soft ? b.soft.map(x => Math.min(1, Math.abs(x) / 40)) : b.s.map(() => 0.75)),
                v: pick("v", b.v || b.s.map(() => 0)),
            };
        }
    } catch (e) { /* keep the last */ }
}

async function fetchArcs() {
    try { app.arcs = await getJSON("api/arcs"); } catch (e) { /* keep the last */ }
}

// A GuoWang satellite's newest pass the site census judged sets its silent mark: heard clears it,
// a covered pass with no acquisition sets it. One the census has not judged keeps the library's.
function applyGwPasses() {
    for (const s of app.sats) {
        if (s.sys !== "W" || s.fixed) continue;
        s.lastPass = app.gwPasses[s.catnum] || null;
        s.silent = s.lastPass ? (s.lastPass.heard ? null : {t: s.lastPass.t}) : s.libSilent;
    }
}

async function fetchGwPasses() {
    try { app.gwPasses = await getJSON("api/gw_passes"); } catch (e) { return; }
    applyGwPasses();
}

// ---- frame loop -------------------------------------------------------------------------------

function liveOf(sat) {
    if (!app.live || app.demo || !app.state || !sat.liveKey) return null;
    const s = app.state.sats[sat.liveKey];
    if (!s || !Object.keys(s.sig).length) return null;
    let present = false, cn0 = null;
    for (const g of Object.values(s.sig)) {
        present = present || g.present;
        if (g.cn0 != null && (cn0 == null || g.cn0 > cn0)) cn0 = g.cn0;
    }
    const pulse = present && Object.values(s.nav).some(n => n.synced && n.last_s != null && n.last_s < 120);
    return {present, cn0, pulse};
}

// Once a second of wall time (or after a jump): who is up, headings, and tracks. The panel's counts
// are per catalogued satellite above the horizon, so up = locked + unlocked + silent: locked has a
// present lock on any chain, silent was silent on its last pass and is not locked, and a satellite
// still raising its orbit is counted apart (raising), in none of them.
function coarse(t) {
    const up = {}, silent = {}, locked = {}, raising = {};
    const add = (m, k) => { m[k] = (m[k] || 0) + 1; };
    const count = s => {
        if (s.raising) { add(raising, s.sys); return; }
        add(up, s.sys);
        const live = liveOf(s);
        if (live && live.present) add(locked, s.sys);
        else if (s.silent) add(silent, s.sys);
    };
    for (const s of app.sats) {
        if (s.fixed) {
            const p = app.fixedPos(s);
            s.up = !!p && p.el > -2;
            s.above = !!p && p.el > 0;
            if (s.above) count(s);
            continue;
        }
        const p = look(s, t, app.obs);
        s.up = !!p && p.el > -2;
        s.above = !!p && p.el > 0;
        if (s.above) count(s);
        if (!s.up) { s.track = s === app.selected ? s.track : null; continue; }
        const dt = s.orbit === "LEO" ? 4 : 120;
        const n = look(s, t + dt, app.obs);
        s.next = n ? [n.az, n.el] : null;
        if ((app.showTracks && !s.raising) || s === app.selected) updateTrack(s, t, app.obs);
    }
    if (app.selected && !app.selected.fixed && !app.selected.up) updateTrack(app.selected, t, app.obs);
    app.upCount = up;
    app.upSilent = silent;
    app.upLocked = locked;
    app.upRaising = raising;
}

let frameN = 0;
function frame() {
    const t = app.simTime();
    const wall = performance.now();
    if (wall - app.lastCoarse > 1000 || Math.abs(t - app.lastCoarseT) > 300 * (app.live ? 1 : app.speed)) {
        app.lastCoarse = wall;
        app.lastCoarseT = t;
        coarse(t);
    }
    const items = [];
    const selCode = relayCode(app.selected);
    const rel = selCode && app.live && app.layers.packet && app.state && app.state.relays ? app.state.relays[selCode] : null;
    const packet = new Set(rel ? rel.last : []);

    const show = app.live && !app.demo && app.state ? app.layers.show : "all";
    for (const s of app.sats) {
        if (!app.vis[s.sys] || !s.up) continue;
        const p = s.fixed ? app.fixedPos(s) : look(s, t, app.obs);
        if (!p || p.el < 0) continue;
        const live = liveOf(s);
        if (show !== "all" && s !== app.selected && (show === "locked") !== !!(live && live.present))
            continue;
        items.push({
            sat: s, az: p.az, el: p.el, live,
            nx: s.next ? s.next[0] : null, ny: s.next ? s.next[1] : null,
            label: s.label, arcKey: s.liveKey || s.key,
            sel: s === app.selected, hov: s === app.hovered, hl: s === app.highlight,
            pulse: app.layers.nav && live && live.pulse, pulseOff: (s.prn || s.catnum || 0) * 0.137 % 1,
            rly: packet.has(s.liveKey || s.key),
            relay: app.live ? badgePhase(s.liveKey || s.key, wall) : null,
            ephq: app.layers.ephq ? UI.ephqOf(app, s) : undefined,
            odd: app.layers.odd && !!s.odd,
        });
    }
    sky.mirror = app.mirror;
    sky.draw({sats: items, t, arcs: app.arcs, live: app.live, showTracks: app.showTracks,
              horizon: app.layers.horizon && !app.demo ? app.horizon : null});
    if (frameN++ % 2 === 0) tickClock(t);
    UI.tickCard(app);
    requestAnimationFrame(frame);
}

// ---- chrome -----------------------------------------------------------------------------------

function tickClock(t) {
    const d = new Date(t * 1000);
    $("utc").innerHTML = `<span class="date">${d.toISOString().slice(0, 10)}  </span>${d.toISOString().slice(11, 19)} UTC`;
    const g = t - 315964800 + 18;
    const wk = Math.floor(g / 604800), tw = g - wk * 604800;
    // Whole seconds elapsed, truncated as the UTC clock is, so the two tick together.
    $("gpst").textContent = `GPS week ${wk} · TOW ${Math.floor(tw)} s`;
    if (!app.live) {
        const off = t - app.now();
        const a = Math.abs(off), sgn = off < 0 ? "−" : "+";
        $("offset").textContent = a < 60 ? `${sgn}${a.toFixed(0)} s` : a < 86400 * 2
            ? `${sgn}${Math.floor(a / 3600)} h ${String(Math.floor(a % 3600 / 60)).padStart(2, "0")} m`
            : `${sgn}${(a / 86400).toFixed(1)} d`;
        const sl = $("scrub");
        if (document.activeElement !== sl) sl.value = Math.max(-43200, Math.min(43200, off));
    }
}

// Live or replay, and with another site chosen, that its sky is predicted from the orbits: this
// receiver's locks and decodes belong to its own site and are not shown there.
function setStatus(text, ok) {
    if (app.demo) { text = "live · predicted"; ok = true; }
    $("live-label").textContent = app.live ? text : "replay";
    $("live-label").title = app.demo
        ? `the sky over ${app.demo.name}, predicted from the orbits; this receiver's locks and decodes are shown only from its own site`
        : "";
    $("live-dot").className = "dot " + (app.live ? (ok ? "ok" : "bad") : "replay");
}

function syncTimebar() {
    $("btn-live").classList.toggle("on", app.live);
    $("btn-play").textContent = app.playing ? "❚❚" : "▶";
    for (const b of document.querySelectorAll("[data-speed]"))
        b.classList.toggle("on", !app.live && +b.dataset.speed === app.speed);
    if (app.live) { $("offset").textContent = "now"; $("scrub").value = 0; }
    setStatus(app.state && app.state.ok ? "live" : "no receiver", app.state && app.state.ok);
    if (app.selected) UI.renderCard(app);
}

// drag the side panel's right edge to resize it; the width is remembered in this browser
function sideGrip() {
    const side = $("side"), grip = side.querySelector(".sgrip");
    const setW = w => document.documentElement.style.setProperty("--side-w",
        Math.round(Math.max(240, Math.min(window.innerWidth * 0.6, w))) + "px");
    try {
        const w = +localStorage.getItem("gnss-sky.side-w");
        if (w) setW(w);
    } catch (e) { /* no storage */ }
    grip.addEventListener("pointerdown", e => {
        e.preventDefault();
        grip.setPointerCapture(e.pointerId);
        const x0 = e.clientX, w0 = side.offsetWidth;
        const move = ev => { setW(w0 + ev.clientX - x0); sky.resize(); };
        const up = () => {
            grip.removeEventListener("pointermove", move);
            grip.removeEventListener("pointerup", up);
            try { localStorage.setItem("gnss-sky.side-w", String(side.offsetWidth)); } catch (err) { /* no storage */ }
        };
        grip.addEventListener("pointermove", move);
        grip.addEventListener("pointerup", up);
    });
}

function wire() {
    const canvas = $("sky");
    canvas.addEventListener("pointermove", e => {
        const v = sky.hitTest(e.offsetX, e.offsetY);
        app.hovered = v ? v.sat : null;
        canvas.style.cursor = v ? "pointer" : "default";
        if (e.pointerType === "mouse") UI.showTip(v, e.clientX, e.clientY, app);
    });
    canvas.addEventListener("pointerleave", () => { app.hovered = null; UI.showTip(null); });
    canvas.addEventListener("click", e => {
        const v = sky.hitTest(e.offsetX, e.offsetY);
        UI.showTip(null);
        app.select(v ? v.sat : null);
    });
    $("systems").addEventListener("click", e => {
        const h = e.target.closest("header[data-sys]");
        if (h) {
            app.vis[h.dataset.sys] = !app.vis[h.dataset.sys];
            savePrefs();
            UI.renderSystems(app);
            return;
        }
        const r = e.target.closest("[data-key]");
        if (r) {
            const sat = app.byKey[r.dataset.key];
            if (sat) app.select(sat);
        }
    });
    $("btn-live").onclick = () => { setSim(app.now(), {live: true, playing: true, speed: 1}); };
    $("btn-play").onclick = () => {
        const t = app.simTime();
        setSim(t, {playing: !app.playing});
    };
    for (const b of document.querySelectorAll("[data-speed]"))
        b.onclick = () => setSim(app.simTime(), {playing: true, speed: +b.dataset.speed});
    $("scrub").oninput = e => setSim(app.now() + +e.target.value, {playing: false});
    $("layers-btn").onclick = e => { e.stopPropagation(); layersMenu(); };
    $("layers-menu").addEventListener("click", e => {
        e.stopPropagation();
        const sh = e.target.closest("button[data-show]");
        if (sh) {
            app.layers.show = sh.dataset.show;
            for (const x of $("layers-menu").querySelectorAll("button[data-show]"))
                x.classList.toggle("on", x.dataset.show === app.layers.show);
            savePrefs();
            return;
        }
        const b = e.target.closest("button[data-layer]");
        if (!b) return;
        const k = b.dataset.layer;
        if (k === "tracks") {
            app.showTracks = !app.showTracks;
            app.lastCoarse = 0;
        } else {
            app.layers[k] = !app.layers[k];
        }
        b.classList.toggle("on", k === "tracks" ? app.showTracks : app.layers[k]);
        savePrefs();
    });
    document.addEventListener("click", () => { $("layers-menu").hidden = true; });
    sideGrip();
    $("btn-mirror").onclick = () => {
        app.mirror = !app.mirror;
        $("btn-mirror").textContent = app.mirror ? "Looking up" : "Map view";
    };
    $("site-btn").onclick = e => { e.stopPropagation(); $("layers-menu").hidden = true; siteMenu(); };
    $("site-menu").addEventListener("click", e => {
        const b = e.target.closest("button[data-i]");
        if (!b) return;
        $("site-menu").hidden = true;
        const i = b.dataset.i;
        if (i === "rx") setSite(null);
        else if (i === "me") navigator.geolocation.getCurrentPosition(
            p => setSite({name: "My location", lat: p.coords.latitude, lon: p.coords.longitude, alt: p.coords.altitude || 0}),
            () => {});
        else setSite(PLACES[+i]);
    });
    document.addEventListener("click", () => { $("site-menu").hidden = true; });
    $("side-toggle").onclick = () => { document.body.classList.toggle("side-open"); sky.resize(); };
    $("card").addEventListener("click", e => {
        const link = e.target.closest("[data-selkey]");
        if (link) {
            const s = app.sats.find(x => x.liveKey === link.dataset.selkey || x.key === link.dataset.selkey);
            app.highlight = null;
            if (s) app.select(s);
            return;
        }
        const row = e.target.closest(".navrow[data-nav]");
        if (row && app.selected) openPayload(app, app.selected, row.dataset.nav);
    });
    $("card").addEventListener("mouseover", e => {
        const link = e.target.closest("[data-selkey]");
        app.highlight = link ? app.sats.find(x => x.liveKey === link.dataset.selkey || x.key === link.dataset.selkey) : null;
    });
    wirePayload(app);
    window.addEventListener("keydown", e => {
        if (e.key === "Escape") {
            const open = ["pos-menu", "health-menu"].find(id => !$(id).hidden);
            if (open) $(open).hidden = true;
            else if (app.payload && app.payload.menu) { app.payload.menu = null; renderPayload(app); }
            else if (app.payload) closePayload(app);
            else app.select(null);
        }
        if (e.key === " " && e.target === document.body) { e.preventDefault(); $("btn-play").click(); }
    });
    window.addEventListener("resize", () => sky.resize());
}

async function main() {
    wire();
    const cfg = await getJSON("api/config");
    app.cfg = cfg;
    wireHealth(app);
    wirePosition(app);
    app.rxSite = cfg.site;
    // ?lat=..&lon=..[&name=..] opens on that site in demo mode; a server without a site
    // starts on the first place
    const q = new URLSearchParams(location.search);
    const qlat = parseFloat(q.get("lat")), qlon = parseFloat(q.get("lon"));
    if (isFinite(qlat) && isFinite(qlon)) app.demo = {name: q.get("name") || `${qlat.toFixed(2)}, ${qlon.toFixed(2)}`, lat: qlat, lon: qlon};
    else if (!app.rxSite) app.demo = PLACES[0];
    setSite(app.demo);
    if (cfg.name) $("rxname").textContent = cfg.name;
    document.title = cfg.name ? `GNSS Sky · ${cfg.name}` : "GNSS Sky";
    await loadElements();
    getJSON("api/horizon").then(h => { app.horizon = h; }).catch(() => {});
    connect();
    fetchArcs();
    fetchGwPasses();
    setInterval(fetchArcs, 30000);
    setInterval(fetchGwPasses, 60000);
    setInterval(fetchDetail, 5000);
    setInterval(fetchBits, 1000);
    setInterval(() => fetchPayload(app), 2000);
    setInterval(() => loadElements().catch(() => {}), 6 * 3600 * 1000);
    sky.resize();
    syncTimebar();
    requestAnimationFrame(frame);
}

main().catch(e => {
    setStatus("failed to load: " + e.message, false);
    console.error(e);
});
