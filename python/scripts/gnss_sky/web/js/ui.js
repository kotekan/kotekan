// Side panel (constellations), satellite card and tooltip.

import {SYSTEMS, SYS_ORDER, NAV, CS_ABOUT, broadcasts, matchSig, matchNav, navPhase} from "./catalog.js";
import {look, rangeRate, dopplerHz} from "./orbit.js";

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (x, n = 0) => x == null || !isFinite(x) ? "–" : Number(x).toFixed(n);
const hhmm = t => new Date(t * 1000).toISOString().slice(11, 16);
const ago = s => s == null ? "–" : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min`
                                          : `${(s / 3600).toFixed(1)} h`;
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const tow = s => `${DAYS[Math.floor(s / 86400) % 7]} ${String(Math.floor(s % 86400 / 3600)).padStart(2, "0")}:` +
                 `${String(Math.floor(s % 3600 / 60)).padStart(2, "0")}`;

// A chain's bar: the tracked code's C/N0, and below it the data component's where the chain has
// one. A pilot is drawn full colour, data pale, so a data-only chain's single bar is pale.
function cn0Bar(cn0, present, data, dataOnly) {
    const w = v => v == null ? 0 : Math.max(4, Math.min(100, (v - 20) / 30 * 100));
    const d = data ? `<i class="d" style="width:${w(data.cn0)}%"></i>` : "";
    return `<span class="bar${present ? "" : " weak"}${data ? " two" : ""}${dataOnly ? " data" : ""}">` +
           `<i style="width:${w(cn0)}%"></i>${d}</span>` +
           `<span class="num">${fmt(cn0)}</span>`;
}

// Column head: the pilot code, and the data code's suffix beside it (L5-Q+I, L2C-CL+CM).
const chainHead = c => c.data_short ? `${c.short}+${c.data_short.split("-").pop()}` : (c.short || c.chain);

// ---- side panel -------------------------------------------------------------------------------

// Does this satellite broadcast the signal a chain tracks (the catalogue's signals by block)?
function carries(sat, chain) {
    return broadcasts(sat).signals.some(x => x.sig && x.sig.test(chain.sigid || ""));
}

// One constellation's satellites above the horizon, each once, from the catalogue (raising ones
// apart): the headline, the column heads and the rows are all counted from this, so
// up = locked + unlocked + silent + unreceivable, and each column's x/B is the locks on that
// chain among the rows (locked and unlocked) whose satellite carries its signal.
function systemEntries(app, sys, chains) {
    const st = app.demo ? null : app.state;
    const out = {rows: [], silent: [], unrecv: [], raising: 0, locked: 0};
    for (const s of app.sats) {
        if (s.sys !== sys || !s.above) continue;
        if (s.raising) { out.raising++; continue; }
        const live = st && s.liveKey ? st.sats[s.liveKey] : null;
        const sigs = live ? Object.values(live.sig) : [];
        const locked = sigs.some(g => g.present);
        const best = sigs.length ? Math.max(...sigs.map(g => g.present ? (g.cn0 ?? 0) : -1)) : -2;
        const e = {s, live, locked, best};
        if (locked) { out.locked++; out.rows.push(e); }
        else if (s.silent) out.silent.push(e);
        else if (chains.length && !chains.some(c => carries(s, c))) out.unrecv.push(e);
        else out.rows.push(e);
    }
    out.rows.sort((a, b) => (b.best - a.best) || String(a.s.label).localeCompare(String(b.s.label)));
    out.up = out.rows.length + out.silent.length + out.unrecv.length;
    return out;
}

const EPHQ_TIP = {
    fine: "fine orbit: BRDC or the satellite's own broadcast ephemeris (cm to m); dead-reckonable",
    coarse: "coarse orbit: TLE, OMM or almanac only (hundreds of m to km); searched, not dead-reckoned",
    none: "no orbit held",
};
// The orbit quality the receiver holds for a satellite: the server's grade by catalogue key, else
// "coarse" from its TLE. The panel's diamond and the sky's label diamond both read it.
export function ephqOf(app, sat) {
    return ((app.state && app.state.ephq) || {})[sat.key] || (sat.tle ? "coarse" : "none");
}

function ephqDot(app, sat) {
    const q = ephqOf(app, sat);
    return `<span class="ephq ${q}" title="${EPHQ_TIP[q]}"></span>`;
}

function countTitle(x, tracked) {
    let t = `${x.up} above the horizon`;
    if (tracked) t += `: ${x.locked} locked, ${x.rows.length - x.locked} not locked (the rows)`;
    if (x.silent.length) t += `, ${x.silent.length} silent (⊘)`;
    if (x.unrecv.length) t += `, ${x.unrecv.length} with no signal this receiver tracks`;
    if (x.raising) t += `; and ${x.raising} more still raising their orbits, not counted`;
    return t;
}

export function renderSystems(app) {
    const el = $("systems");
    const st = app.demo ? null : app.state;
    const chains = app.demo ? [] : (app.cfg.chains || []);
    // The pilot/data key, where the receiver despreads data components (cfg.bar_key).
    let html = chains.length && app.cfg.bar_key !== false ? `<div class="barkey" title="each column is one tracked chain: a pilot code full colour, ` +
        `a data code pale; where a chain despreads its data component beside the pilot, it is the thinner bar below">` +
        `<span class="bar"><i></i></span>pilot <span class="bar data"><i></i></span>data</div>` : "";
    for (const sys of SYS_ORDER) {
        const meta = SYSTEMS[sys];
        const sysChains = chains.filter(c => c.constellation === sys);
        const x = systemEntries(app, sys, sysChains);
        const up = x.up, lockedUp = x.locked, quiet = x.silent.length, raising = x.raising;
        const unrecv = x.unrecv.length;
        const off = !app.vis[sys];
        html += `<section class="sys${off ? " off" : ""}" style="--c:${meta.color}">
          <header data-sys="${sys}" title="show / hide">
            <span class="swatch"></span><b>${meta.name}</b>
            <span class="count" title="${esc(countTitle(x, sysChains.length))}">${up} up${sysChains.length ? ` · <em>${lockedUp}</em> locked · ${x.rows.length - lockedUp} unlocked` : ""}${quiet ? ` · ${quiet} ⊘` : ""}${unrecv ? ` · ${unrecv} not receivable` : ""}${raising ? ` <span class="raise">+${raising} raising</span>` : ""}</span>
          </header>`;
        if (!off && sysChains.length && !app.live) {
            html += `<div class="note">Replay: lock columns show the receiver now</div>`;
        }
        if (!off && sysChains.length) {
            // column heads: each chain's signal, locked on it / the rows whose satellite carries it
            html += `<div class="rows"><div class="row head"><span class="key"></span><span class="sigs">` +
                sysChains.map(c => {
                    const cs = (st && st.chains.find(y => y.chain === c.chain)) || {};
                    const car = x.rows.filter(e => carries(e.s, c));
                    const on = car.filter(e => e.live && e.live.sig[c.chain] && e.live.sig[c.chain].present).length;
                    return `<span class="colh${cs.ok === false ? " bad" : ""}" title="${esc(c.label)}` +
                           `${c.data_only ? ", a data-only signal: the tracked code carries the navigation data, no pilot" : ""}` +
                           `${c.data_short ? ` (bar) and its data component ${esc(c.data_short)} (the thinner bar below)` : ""}: ` +
                           `locked on it / satellites above the horizon that broadcast it (the broker: ` +
                           `${cs.present ?? "–"} locked of ${cs.tracked ?? "–"} assigned a tracker)">` +
                           `<span>${esc(chainHead(c))}</span>` +
                           `<span><b>${on}</b>/${car.length}</span></span>`;
                }).join("") + `</span><span></span><span></span></div>` + x.rows.map(({s: sat, live}) => {
                const key = sat.liveKey || sat.key;
                const s = live || {sig: {}, nav: {}};
                const label = sat.label || key;
                const navOk = Object.values(s.nav).some(n => navFresh(n));
                const now = app.now();
                // flash the dot once per newly decoded message (GuoWang's pages are stamped
                // when they ended, up to a decoder poll or two before they arrive)
                const lastT = Math.max(0, ...Object.values(s.nav).map(n =>
                    n.prog && n.prog.ev.length ? n.prog.ev[n.prog.ev.length - 1][0] : 0));
                app.flashSeen = app.flashSeen || {};
                const fresh = lastT > (app.flashSeen[key] || 0) && now - lastT < 12;
                if (fresh) app.flashSeen[key] = lastT;
                const navEph = Object.values(s.nav).some(n => n.eph);
                const tip = sys === "W" ? ` title="${sat.liveKey ? "code " + esc(sat.liveKey.slice(1)) : "no tracker: codes " + esc((sat.codes || []).join(", ") || "unknown")}"`
                    : sys === "X" ? ` title="${esc(sat.name)}: pilot code ${sat.codes[0]}, data code ${sat.codes[1]}"` : "";
                const mark = (sat.silent ? ` <span title="${esc(silentNote(sat))}">⊘</span>` : "") +
                    (sat.odd ? ` <span class="odd" title="${esc(sat.odd.title + " (" + sat.odd.tag + ")")}">✱</span>` : "");
                return `<div class="row${app.selected === sat ? " sel" : ""}" data-key="${esc(sat.key)}">
                  <span class="key"${tip}>${esc(label)}${mark}</span>
                  <span class="sigs">${sysChains.map(c => {
                      const g = s.sig[c.chain], d = s.sig[c.chain + ":data"];
                      const tip = `${c.short} ${fmt(g && g.cn0, 1)}` + (d ? ` · ${c.data_short} ${fmt(d.cn0, 1)}` : "") + " dB-Hz";
                      return g ? `<span class="sig" title="${esc(tip)}">${cn0Bar(g.cn0, g.present, d, c.data_only)}</span>`
                               : `<span class="sig none"></span>`;
                  }).join("")}</span>
                  ${app.cfg.nav === false ? "<span></span>" : `<span class="nav ${navOk ? (navEph ? "eph" : "on") : ""}${fresh ? " fresh" : ""}" title="${navOk ? "nav data synced" +
                      (navEph ? ", ephemeris decoded" : "") : "no nav sync"}"></span>`}
                  ${ephqDot(app, sat)}
                </div>`;
            }).join("") + `</div>`;
            const names = list => list.map(e => esc(e.s.label || e.s.key)).join(", ");
            if (x.silent.length)
                html += `<div class="note">⊘ silent: ${names(x.silent)}</div>`;
            if (x.unrecv.length)
                html += `<div class="note">no signal this receiver tracks: ${names(x.unrecv)}</div>`;
        } else if (!off && !app.demo) {
            html += `<div class="note">Not tracked by this receiver</div>`;
        }
        html += `</section>`;
    }
    el.innerHTML = html;
}

// ---- satellite card ---------------------------------------------------------------------------

// C/N0 over the last hour (a LEO pass: 15 min, as a GuoWang code's history also holds the
// other satellites sharing it).
function spark(hist, t1, span = 3600) {
    const W = 120, H = 26, t0 = t1 - span;
    let d = "", pen = false, last = null;
    for (const [t, cn0, pres] of hist || []) {
        if (t < t0 || cn0 == null || !pres) { pen = false; continue; }
        const x = (t - t0) / span * W, y = H - Math.max(0, Math.min(1, (cn0 - 20) / 30)) * H;
        d += (pen && t - last < 20 ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
        pen = true;
        last = t;
    }
    return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><path d="${d}"/></svg>`;
}

// GuoWang's 1500 bit/s channel carries ephemerides and clocks for GPS, Galileo and BeiDou
// satellites; this receiver does not decode that channel yet.
function relayRow(sat, eph) {
    if (!"GEC".includes(sat.sys)) return "";
    const r = (eph || []).find(e => e.src === "gw_relay");
    if (r) {
        const age = Date.now() / 1000 - r.t_unix;
        return `<tr><th>GuoWang relay<small>decoded here, 1500 bit/s CSK, <a class="satlink" data-selkey="W${esc(r.code)}" title="select the GuoWang satellite that relayed it">code ${esc(r.code)}</a></small></th>` +
               `<td>toe ${hhmm(r.toe_unix)} UTC${r.dpos_m != null ? ` · ${fmt(r.dpos_m, 1)} m from BRDC` : ""}` +
               `${r.dclk_ns != null ? ` · clock ${fmt(r.dclk_ns)} ns` : ""} · heard ${ago(age)} ago</td></tr>`;
    }
    return `<tr class="dim"><th>GuoWang relay<small>1500 bit/s CSK channel</small></th>` +
           `<td>carries ephemerides and clocks of the GNSS satellites near the sender; none heard for this one yet</td></tr>`;
}

// A decoder holds its sync after a satellite's signal is gone, so "synced" is shown only while
// messages arrive: an event in the last 90 s where the decoder reports progress, else a decode
// in the last 2 min.
function navFresh(n) {
    if (n.prog) return n.prog.ev.length > 0;
    return !!n.synced && n.last_s != null && n.last_s < 120;
}

// The messages a decoder finished over the last 60 s, one tick per event (taller for several
// at once), over the message boundaries in system time.
function drawTicks(cv, id, sys, prog, now) {
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const t0 = now - 60, m = NAV[id];
    const p = navPhase(id, sys, now);
    if (p && m.msg >= 2) {
        c.fillStyle = "rgba(140,170,255,0.16)";
        for (let tb = now - p.msg; tb > t0; tb -= m.msg) c.fillRect((tb - t0) / 60 * W, 0, 1, H);
    }
    for (const [t, dn] of prog.ev) {
        if (t < t0) continue;
        const x = (t - t0) / 60 * W, age = now - t;
        const h = Math.min(1, 0.45 + 0.15 * dn) * (H - 2);
        c.fillStyle = age < 2 ? "rgba(140,255,200,1)" : "rgba(61,220,151,0.8)";
        c.fillRect(x - 1.5, H - h, 3, h);
    }
}

export function renderCard(app) {
    const sat = app.selected;
    const card = $("card");
    if (!sat) { card.hidden = true; return; }
    card.hidden = false;
    const t = app.simTime();
    const meta = SYSTEMS[sat.sys];
    const bc = broadcasts(sat);
    const liveKey = app.live && !app.demo ? sat.liveKey : null;
    const live = liveKey && app.state ? app.state.sats[liveKey] : null;
    const det = app.detail && app.detail.key === (sat.liveKey || sat.key) ? app.detail : null;
    const pos = sat.fixed ? app.fixedPos(sat) : look(sat, t, app.obs);
    const rr = sat.fixed ? null : rangeRate(sat, t, app.obs);
    const chains = app.cfg.chains || [];

    let status = "Below horizon", cls = "muted";
    if (pos && pos.el > 0) { status = "Above horizon"; cls = ""; }
    const locked = !!live && Object.values(live.sig).some(g => g.present);
    if (live) {
        status = locked ? "Locked" : "Acquiring";
        cls = locked ? "good" : "warn";
    }
    const title = sat.sys === "W" ? sat.name.replace(/^HULIANWANG\s+/, "") : sat.sys === "X" ? sat.label : sat.key;
    const codeNote = liveKey ? ` · code ${liveKey.slice(1)}`
        : (sat.codes || []).length ? ` · code ${sat.codes.join("/")}${sat.predicted ? " (predicted)" : ""}` : "";
    const sub = sat.sys === "W" ? `GuoWang · LEO${codeNote}`
        : sat.sys === "X" ? `${esc(sat.name)} · LEO · pilot code ${sat.codes[0]}, data code ${sat.codes[1]}`
        : [meta.name, sat.name, bc.block].filter(Boolean).map(esc).join(" · ");

    let h = `<header style="--c:${meta.color}">
        <span class="glyph"></span>
        <div><h2>${esc(title)}</h2><div class="sub">${sub}</div></div>
        <button id="card-close" aria-label="close">×</button>
      </header>
      <div class="kv4">
        <div><label>Status</label><span class="pill ${cls}">${status}</span></div>
        <div><label>Az / El</label><span>${pos ? fmt(pos.az, 1) + "° / " + fmt(pos.el, 1) + "°" : "–"}</span></div>
        <div><label>Range</label><span>${pos && pos.range ? fmt(pos.range) + " km" : "–"}</span></div>
        <div><label>Range rate</label><span>${rr != null ? fmt(rr * 1000) + " m/s" : "–"}</span></div>
      </div>` + (sat.raising ? `<p class="note">${raisingNote(sat)}</p>`
        : sat.silent && !locked ? `<p class="note">${silentNote(sat)}</p>`
        : sat.lastPass && !locked ? `<p class="note">${heardNote(sat)}</p>` : "") +
        (sat.odd ? `<p class="note odd">${oddNote(sat)}</p>` : "") +
        (sat.sys === "X" ? `<p class="note">${esc(CS_ABOUT)}</p>` : "");

    // signals
    h += `<h3>Signals</h3><table class="sigtab">`;
    for (const s of bc.signals) {
        const ch = chains.find(c => matchSig([s], c.sigid) && c.constellation === sat.sys);
        const g = live && ch ? live.sig[ch.chain] : null;
        let cell;
        if (g) {
            const hist = det && det.hist[ch.chain];
            const span = sat.orbit === "LEO" ? 900 : 3600;
            const d = live.sig[ch.chain + ":data"];
            cell = `<span class="pill ${g.present ? "good" : "warn"}">${g.present ? "locked" : "acquiring"}</span>` +
                   `<span class="cn0">${fmt(g.cn0, 1)} <small>dB-Hz</small></span>${spark(hist, t, span)}`;
            if (ch.data_only && !ch.data_short) {
                cell = `<div class="comp"><span class="muted small" title="the tracked code carries the navigation data: no pilot">${esc(ch.short)} · data</span>${cell}</div>`;
            }
            if (ch.data_short) {
                cell = `<div class="comp"><span class="muted small">${esc(ch.short)}${ch.data_only ? " · data" : ""}</span>${cell}</div>` +
                    `<div class="comp" title="the data component, despread at the pilot's code phase: C/N0 from its symbol decisions">` +
                    `<span class="muted small">${esc(ch.data_short)}</span>` +
                    (d ? `<span class="cn0">${fmt(d.cn0, 1)} <small>dB-Hz</small></span>${spark(det && det.hist[ch.chain + ":data"], t, span)}`
                       : `<span class="muted small">no symbols</span>`) + `</div>`;
            }
        } else if (ch && ch.capable && sat.sys !== "W" && !ch.capable.includes(+sat.key.slice(1))) {
            cell = `<span class="muted">not broadcast by this satellite</span>`;
        } else if (ch) {
            cell = `<span class="muted">tracked here, not assigned</span>`;
        } else {
            cell = `<span class="muted">not tracked here</span>`;
        }
        const dopTxt = g && g.dop != null ? `Doppler ${fmt(g.dop)} Hz`
                     : rr != null && ch ? `predicted Doppler ${fmt(dopplerHz(rr, s.f * 1e6))} Hz` : "";
        // this signal's post-fit code residual against the position menu's "All" solution
        const pr = ch && app.posSet ? (app.posSet.sats || []).find(x => x.key === (sat.liveKey || sat.key) && x.signal === ch.chain) : null;
        const resTxt = pr && pr.post_m != null
            ? `<span title="post-fit code residual against the whole-array self-survey (Position menu, its ionosphere choice)">range residual ${pr.post_m > 0 ? "+" : ""}${fmt(pr.post_m, 1)} m</span>` : "";
        const sub = [dopTxt, resTxt].filter(Boolean).join(" · ");
        h += `<tr><th>${esc(s.name)}<small>${fmt(s.f, 2)} MHz</small></th><td>${cell}${sub ? `<div class="muted small">${sub}</div>` : ""}</td></tr>`;
    }
    h += `</table>`;
    const jb = app.position && app.position.joint ? app.position.joint[sat.liveKey || sat.key] : null;
    if (jb) {
        h += `<div class="muted small" title="this satellite's bias in the tracker-fed joint clock state: its range error against the model at the configured site, every band together, relative to the state's gauge">` +
             `Range bias, all bands: ${jb.b_m > 0 ? "+" : ""}${fmt(jb.b_m, 1)} ± ${fmt(jb.sigma_m, 1)} m</div>`;
    }

    // nav data
    const navs = live ? Object.entries(live.nav) : [];
    if (navs.length) {
        h += `<h3>Navigation data</h3>`;
        for (const [id, n] of navs) {
            const m = NAV[id] || {name: id};
            const sig = matchNav(bc.signals, id);
            const ch = sig && chains.find(c => matchSig([sig], c.sigid) && c.constellation === sat.sys);
            const locked = !!(ch && live.sig[ch.chain] && live.sig[ch.chain].present);
            const fresh = navFresh(n);
            const pill = fresh ? ["good", "synced"] : n.synced ? ["", "no recent messages"] : ["warn", "searching"];
            const csk = id === "GW_CSK";
            h += `<div class="navrow" data-nav="${esc(id)}" title="click for this message's contents">
              <div class="navhead"><b>${esc(m.name)}</b> <span class="muted">on ${esc(sig ? sig.name : id)}</span>
                <span class="pill ${pill[0]}">${pill[1]}</span>
                <button class="pbtn" aria-label="show the message contents">contents ▸</button>
                ${n.eph ? `<span class="pill good">ephemeris${n.dpos_m != null ? ` · ${fmt(n.dpos_m, 2)} m vs BRDC` : ""}</span>` : ""}</div>
              ${m.what ? `<div class="muted small">${esc(m.what)}</div>` : ""}
              ${app.live ? `<canvas class="bits${csk ? " csk" : ""}" data-bits="${esc(id)}" data-dim="${locked ? 0 : 1}"
                  title="${csk ? "each 2 ms frame's CSK shift (0-63), bright by its power" : "newest symbol decisions"}"></canvas>
                ${locked ? "" : `<div class="small muted">not locked: these decisions are on noise</div>`}` : ""}
              ${app.live && n.prog ? `<canvas class="ticks" data-ticks="${esc(id)}" title="messages decoded, last 60 s"></canvas>
                <div class="small muted" data-prog="${esc(id)}"></div>` : ""}
              ${m.msg ? `<div class="fill"><i data-fill="msg"></i><span data-lab="msg"></span></div>` : ""}
              ${m.frame ? `<div class="fill frame"><i data-fill="frame"></i><span data-lab="frame"></span></div>` : ""}
            </div>`;
        }
    }

    // ephemeris sources
    const eph = det ? det.eph : [];
    if (eph.length) {
        h += `<h3>Ephemerides</h3><table class="ephtab">`;
        for (const e of eph) {
            if (e.src === "gw_relay") continue;
            if (e.src === "gw_nav") {
                h += `<tr><th>Own broadcast<small>decoded here, 125 bit/s channel</small></th><td>issue ${hhmm(e.toe_unix)} UTC` +
                     ` · clock ${fmt(e.clk_ns / 1000, 3)} µs${e.n > 1 ? ` · ${e.n} issues` : ""}</td></tr>`;
            } else if (e.src === "brdc") {
                h += `<tr><th>BRDC<small>IGS merged broadcast</small></th><td>toe ${hhmm(e.toe_unix)} UTC` +
                     `${e.iod != null ? ` · IODE ${e.iod}` : ""}${e.health ? ` · <span class="warn">unhealthy</span>` : " · healthy"}</td></tr>`;
            } else {
                const m = NAV[e.signal] || {name: e.signal};
                const sig = matchNav(bc.signals, e.signal);
                h += `<tr><th>Own ${esc(m.name)}<small>decoded here, ${esc(sig ? sig.name : "")}</small></th>` +
                     `<td>toe ${e.toe != null ? tow(e.toe) : "–"}${e.dpos_m != null ? ` · ${fmt(e.dpos_m, 2)} m from BRDC` : ""}</td></tr>`;
            }
        }
        h += relayRow(sat, eph);
        h += `</table>`;
    } else if (relayRow(sat, eph)) {
        h += `<h3>Ephemerides</h3><table class="ephtab">${relayRow(sat, eph)}</table>`;
    }
    if (sat.sys === "W" && det && !eph.some(e => e.src === "gw_nav")) {
        h += `<div class="muted small">No broadcast issue decoded here yet: the orbit is from the published TLE.</div>`;
    }

    // orbit
    if (sat.elements) {
        const o = sat.elements;
        h += `<h3>Orbit</h3><div class="kv4">
          <div><label>Type</label><span>${sat.orbit}</span></div>
          <div><label>Altitude</label><span>${fmt(o.alt_km)} km</span></div>
          <div><label>Period</label><span>${o.period_min > 1000 ? fmt(o.period_min / 60, 2) + " h" : fmt(o.period_min, 1) + " min"}</span></div>
          <div><label>Inclination</label><span>${fmt(o.incl_deg, 2)}°</span></div>
          <div><label>Eccentricity</label><span>${fmt(o.ecc, 4)}</span></div>
          <div><label>RAAN</label><span>${fmt(o.raan_deg, 1)}°</span></div>
          <div><label>NORAD</label><span>${esc(o.norad)}</span></div>
          <div><label>TLE age</label><span>${ago(Date.now() / 1000 - sat.epoch)}</span></div>
        </div>`;
    } else if (sat.fixed && sat.sys === "W") {
        h += `<h3>Orbit</h3><div class="muted small">No catalogued satellite carries this code here; ` +
             `position from the broker's GuoWang table.</div>`;
    } else if (sat.fixed) {
        h += `<h3>Orbit</h3><div class="muted small">Geostationary; position from the broadcast SBAS almanac.</div>`;
    }
    // The card is rebuilt on every data update: keep the reader's place unless the satellite changed.
    const keep = card.dataset.key === sat.key ? card.scrollTop : 0;
    card.innerHTML = h;
    card.dataset.key = sat.key;
    card.scrollTop = keep;
    $("card-close").onclick = () => app.select(null);
}

// The newest symbol decisions, scrolling in from the right: one bar per symbol, up or down
// by its sign, its height by the soft value where the source exports one. GuoWang's CSK
// symbols are six-bit values: one bar per 2 ms frame, its height the shift (0-63), its
// brightness the shift's power. Drawn b.lag behind the newest symbol, on the signal's own
// time (b.off), so each poll's symbols arrive before they scroll into view. Dimmed when the
// signal is not locked: the decisions are then on noise.
function drawBits(cv, b, wall, dim) {
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const csk = b && b.kind === "csk";
    c.fillStyle = "rgba(140,170,255,0.18)";
    c.fillRect(0, csk ? H - 1 : H / 2, W, 1);
    if (!b) return;
    const win = Math.min(4, Math.max(csk ? 0.5 : 1, 120 * b.dt));
    const t1 = wall + b.off - b.lag, t0 = t1 - win;
    const w = Math.max(1, W / (win / b.dt) - 1);
    const dimA = dim ? 0.3 : 1;
    for (let k = 0; k < b.t.length; k++) {
        const t = b.t[k];
        if (t < t0 || t > t1) continue;
        const x = (t - t0) / win * W;
        const fade = Math.min(1, (x / W) * 3) * dimA;
        if (csk) {
            const h = Math.max(2, (b.v[k] + 1) / 64 * (H - 2));
            c.fillStyle = `rgba(92,214,196,${b.a[k] * fade})`;
            c.fillRect(x - w, H - 1 - h, w, h);
            continue;
        }
        const h = Math.max(2, b.a[k] * (H / 2 - 2));
        c.fillStyle = b.s[k] > 0 ? `rgba(127,178,255,${0.9 * fade})` : `rgba(255,209,102,${0.8 * fade})`;
        c.fillRect(x - w, b.s[k] > 0 ? H / 2 - h : H / 2 + 1, w, h);
    }
}

// Per frame: the symbol strips and nav fill bars of the open card.
export function tickCard(app) {
    const sat = app.selected;
    if (!sat || $("card").hidden) return;
    const t = app.simTime();
    const wall = performance.now() / 1000;
    for (const cv of document.querySelectorAll("canvas.bits"))
        drawBits(cv, app.bits && app.bits[cv.dataset.bits], wall, cv.dataset.dim === "1");
    const nav = app.live && app.state && sat.liveKey && app.state.sats[sat.liveKey]
        ? app.state.sats[sat.liveKey].nav : {};
    for (const cv of document.querySelectorAll("canvas.ticks")) {
        const prog = nav[cv.dataset.ticks] && nav[cv.dataset.ticks].prog;
        if (!prog) continue;
        const now = app.now();
        drawTicks(cv, cv.dataset.ticks, sat.sys, prog, now);
        const lab = document.querySelector(`[data-prog="${cv.dataset.ticks}"]`);
        const recent = prog.ev.filter(e => e[0] > now - 60).reduce((a, e) => a + e[1], 0);
        const last = prog.ev.length ? now - prog.ev[prog.ev.length - 1][0] : null;
        if (lab) lab.textContent = `${recent} decoded in the last minute` +
            (last != null ? ` · last ${ago(last)} ago` : "") + ` · ${prog.n} since the decoder started`;
    }
    for (const row of document.querySelectorAll(".navrow")) {
        const id = row.dataset.nav;
        const p = navPhase(id, sat.sys, t);
        if (!p) continue;
        const m = NAV[id];
        const set = (k, x, tot, name) => {
            const i = row.querySelector(`[data-fill="${k}"]`), l = row.querySelector(`[data-lab="${k}"]`);
            if (!i) return;
            i.style.width = (100 * x / tot).toFixed(1) + "%";
            l.textContent = `${name} ${x.toFixed(1)} / ${tot} s`;
        };
        set("msg", p.msg, m.msg, m.msg_name || (m.frame ? "page" : "message"));
        if (p.frame != null) set("frame", p.frame, m.frame, m.frame_name);
    }
}

export function raisingNote(sat) {
    return `⌃ still raising its orbit (mean altitude ${sat.alt_km ?? "?"} km, off every shell the transmitting satellites hold): not a navigation source yet, so not counted as up`;
}

// A satellite --oddballs marks as an exception in its constellation.
export function oddNote(sat) {
    const o = sat.odd;
    return `✱ <b>${esc(o.title)}</b> (${esc(o.tag)}): ${esc(o.note)}` + (o.chord ? ` CHORD: ${esc(o.chord)}.` : "");
}

// "MM-DD HH:MMZ" of an ISO UTC time.
function passTime(t) {
    return `${t.slice(5, 10)} ${t.slice(11, 16)}Z`;
}

// A GuoWang satellite silent on its last pass: the site census's newest judged pass (t), else the
// library's last checked close pass. One --oddballs lists silent (listed) is silent throughout.
export function silentNote(sat) {
    const s = sat.silent || {};
    if (s.listed) return "⊘ silent: not transmitting (see ✱)";
    const when = s.t ? `last pass, ${passTime(s.t)}`
        : `last checked pass${s.checked ? ", " + s.checked : ""} (library)`;
    return `⊘ silent during ${when}` + (sat.predicted ? "; its predicted code is searched" : "");
}

// A GuoWang satellite the site census heard on its newest judged pass.
export function heardNote(sat) {
    return `heard during last pass, ${passTime(sat.lastPass.t)}`;
}

export function showTip(v, x, y, app) {
    const tip = $("tip");
    if (!v) { tip.hidden = true; return; }
    const meta = SYSTEMS[v.sat.sys];
    const l = v.live;
    tip.innerHTML = `<b style="color:${meta.color}">${esc(v.label)}</b> <span class="muted">${esc(v.sat.name || meta.name)}</span><br>
        az ${fmt(v.az, 1)}° · el ${fmt(v.el, 1)}°${l ? ` · ${l.present ? "locked" : "acquiring"}${l.cn0 != null ? ` · ${fmt(l.cn0, 1)} dB-Hz` : ""}` : ""}` +
        (v.sat.raising ? `<br><span class="muted">${raisingNote(v.sat)}</span>`
         : v.sat.silent ? `<br><span class="muted">${silentNote(v.sat)}</span>`
         : v.sat.lastPass && !(l && l.present) ? `<br><span class="muted">${heardNote(v.sat)}</span>` : "") +
        (v.sat.odd ? `<br><span class="muted">✱ ${esc(v.sat.odd.title)} (${esc(v.sat.odd.tag)})</span>` : "");
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.min(window.innerWidth - r.width - 8, x + 14) + "px";
    tip.style.top = Math.max(8, y - r.height - 10) + "px";
}
