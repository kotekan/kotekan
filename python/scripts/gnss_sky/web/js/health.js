// The receiver-health menu (top left): front end and band, ADC levels, frame flow, clock, compute,
// new objects (the code discovery) and services, each line marked good / warn / bad, or note for a
// setting with no right value; the button's dot is the worst of them, notes left out. Polled every
// 5 s, every 2 s while open.

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (x, n = 0) => x == null || !isFinite(x) ? "–" : Number(x).toFixed(n);
const dur = s => s == null ? "–" : s < 3600 ? `${Math.round(s / 60)} min` : s < 172800 ? `${(s / 3600).toFixed(1)} h`
                                    : `${(s / 86400).toFixed(1)} d`;
const RANK = {note: -1, good: 0, warn: 1, bad: 2};

let health = null, prevTelem = null, telemRate = null;

export async function fetchHealth(app) {
    try {
        const r = await fetch("api/health");
        const d = await r.json();
        if (!d || !d.t) { $("health-btn").hidden = true; return; }
        $("health-btn").hidden = false;
        const td = d.pipeline && d.pipeline.telem_dropped;
        if (prevTelem && td != null && d.t > prevTelem[0]) telemRate = Math.max(0, (td - prevTelem[1]) / (d.t - prevTelem[0]));
        if (td != null) prevTelem = [d.t, td];
        health = d;
        renderHealth(app);
    } catch (e) { /* keep the last */ }
}

// [label, value html, status, hint] rows per section.
function sections(d, app) {
    const fe = d.frontend || {}, adc = d.adc || {}, p = d.pipeline || {}, c = d.clock || {}, cp = d.compute || {};
    const rms = Math.max(adc.rms_i || 0, adc.rms_q || 0);
    const rail = adc.railfrac;
    const bias = c.freq_bias_hz;
    const j = c.joint, jfit = !!j && !j.deaf && (j.n_sats || 0) >= 4, jb = j ? j.bias_hz : null;
    const out = [];
    out.push(["Front end", [
        ["LO, sample rate", `${fmt(fe.lo_mhz, 2)} MHz · ${fmt(fe.fs_msps, 2)} MS/s complex`, "good"],
        ["gain", `${fmt(fe.gain_db)} dB (${esc(fe.gain_mode || "–")})`, "good"],
        ["antenna LNA power", fe.bias_tee ? "on (bias tee)" : "off", "note",
         "whether the receiver powers the antenna: an active antenna can be powered from elsewhere instead"],
        ["reference", `${fmt(fe.ref_mhz)} MHz in · PLL ${fe.pll_locked ? "locked" : "NOT locked"}`, fe.pll_locked ? "good" : "bad"],
        ["RFIC temperature", `${fmt(fe.temp_c, 1)} °C`, fe.temp_c == null ? "warn" : fe.temp_c < 70 ? "good" : fe.temp_c < 85 ? "warn" : "bad"],
        ["firmware", `FX3 ${esc(fe.fw || "–")} · FPGA ${esc(fe.fpga || "–")}`, "good"],
    ]]);
    out.push(["ADC", [
        ["RMS I / Q", `${fmt(adc.rms_i, 1)} / ${fmt(adc.rms_q, 1)} counts`, rms >= 10 && rms <= 60 ? "good" : rms >= 5 && rms <= 200 ? "warn" : "bad",
         "the 12-bit ADC's level; about 20-30 counts outdoors here"],
        ["mean I / Q", `${fmt(adc.mean_i, 2)} / ${fmt(adc.mean_q, 2)} counts`, Math.abs(adc.mean_i || 0) < 5 && Math.abs(adc.mean_q || 0) < 5 ? "good" : "warn"],
        ["railing", rail == null ? "–" : rail === 0 ? "none" : `${(rail * 1e6).toFixed(1)} ppm of samples`,
         rail == null ? "warn" : rail < 1e-5 ? "good" : rail < 1e-3 ? "warn" : "bad", "samples at full scale (clipping)"],
    ]]);
    out.push(["Frames", [
        ["frame rate", `${fmt(p.frames_per_s, 2)} of ${fmt(p.frames_expected, 1)} per s`, p.frames_per_s == null ? "warn"
            : p.frames_per_s > p.frames_expected - 1 ? "good" : "bad", "16 ms frames reaching the GPU"],
        ["frames dropped", `${fmt(p.valve_dropped)} since kotekan started` +
            Object.entries(p.other_valves_dropped || {}).map(([k, v]) => ` · ${esc(k)} ${fmt(v)}`).join(""), p.valve_dropped ? "warn" : "good", "the valve drops a frame when the GPU falls behind"],
        ["telemetry dropped", telemRate == null ? `${fmt(p.telem_dropped)} since start` : `${fmt(telemRate, 1)} per s now · ${fmt(p.telem_dropped)} since start`,
         telemRate == null ? (p.telem_dropped ? "warn" : "good") : telemRate < 0.5 ? "good" : "warn", "tracker records the broker could not take in time"],
    ]]);
    out.push(["Clock", [
        jfit ? ["frequency bias at L5", `${jb > 0 ? "+" : ""}${fmt(jb, 2)} Hz · ${fmt(j.ppb, 3)} ppb (joint clock, ${j.n_sats} sats)`,
                Math.abs(jb) < 50 ? "good" : Math.abs(jb) < 300 ? "warn" : "bad",
                "the receiver clock's rate against GPS, from the trackers' joint clock state; every chain's search hints and seeds take it from there"]
             : ["frequency bias at L5", bias == null ? (c.freq_bias_note || "–") : `${bias > 0 ? "+" : ""}${bias} Hz · ${fmt(bias / 1176.45, 2)} ppb (${c.freq_bias_held ? "held" : `${c.freq_bias_sats} sats`}, gps_l5 search)`,
                bias == null ? "warn" : Math.abs(bias) < 50 ? "good" : Math.abs(bias) < 300 ? "warn" : "bad",
                "the joint clock state is absent or unfit, so this is the gps_l5 chain's own search solve; 'held' when no detection passed its gates"],
        ["joint clock", j ? `${j.n_sats} sats · σ ${fmt(j.clk_sigma, 3)} chips${j.deaf ? " · DEAF" : ""}` : "–",
         jfit ? "good" : "warn", "the receiver clock every chain dead-reckons from, solved from the trackers' code residuals (σ in 10.23 Mcps chips)"],
        ["time base", (c.time_base_suspect || []).length ? `suspect on ${c.time_base_suspect.length} chain(s)` : "consistent",
         (c.time_base_suspect || []).length ? "warn" : "good", (c.time_base_suspect || []).join(", ")],
        ["system clock", c.ntp_offset_ms == null ? "–" : `${fmt(c.ntp_offset_ms, 2)} ms from NTP`,
         c.ntp_offset_ms == null ? "warn" : Math.abs(c.ntp_offset_ms) < 5 ? "good" : "warn"],
    ]]);
    out.push(["Compute", [
        ["GPU", `${fmt(cp.gpu_util)} % busy · ${fmt(cp.gpu_temp_c)} °C · ${fmt(cp.gpu_power_w, 0)} W`, cp.gpu_util == null ? "warn" : cp.gpu_util < 80 ? "good" : cp.gpu_util < 95 ? "warn" : "bad"],
        ["CPU", `${fmt(cp.cpu_util)} % of ${fmt(cp.cpus)} cores`, cp.cpu_util == null ? "good" : cp.cpu_util < 75 ? "good" : "warn"],
    ]]);
    if (d.discover) out.push(["New objects", discoverRows(d.discover)]);
    out.push(["Services", (d.units || []).map(u => [u.label || u.name.replace(/^gnss-/, ""),
        u.state === "done" ? "ran, exited cleanly" : `${esc(u.state)} · up ${dur(u.up_s)}`,
        u.state === "active" || u.state === "done" ? "good" : u.state === "activating" ? "warn" : "bad"])]);
    return out;
}

// The code discovery (code_discover.py): each family's object being swept and its candidates, then
// the last week's new catalogue objects and codes found, newest first.
function discoverRows(dc) {
    if (dc.error) return [["code discovery", "no state", "warn", dc.error]];
    const rows = [], stale = dc.age_s == null || dc.age_s > 120;
    const chance = p => p == null ? "–" : Number(p).toExponential(0);
    for (const x of Object.values(dc.families || {})) {
        const t = x.target;
        const what = t ? `${esc(t.name)} (${t.catnum}) · ${fmt(t.tried)} of 2047 codes` +
                         (t.best ? ` · best SNR ${fmt(t.best[0], 1)}, PRN ${t.best[1]}` : "")
                       : "idle: no uncoded object high enough";
        rows.push([`${x.label} sweep`, `${what} · ${fmt(x.uncoded)} uncoded`, stale || !x.stage_ok ? "warn" : "note",
                   stale ? `the discovery has not written its state for ${dur(dc.age_s)}`
                         : !x.stage_ok ? "its kotekan stage does not answer" : "the uncoded object whose codes are being swept"]);
        for (const c of x.open || [])
            rows.push(["candidate", `${esc(c.name)} · PRN ${c.code} · ${esc(c.status)} · re-checks ${esc(c.rechecks)}`, "note",
                       "a hit being re-checked about a minute apart: two re-checks at its Doppler make it a code"]);
    }
    for (const r of dc.recent || []) {
        const when = (r.t || "").slice(5, 16).replace("T", " ") + "Z";
        const fam = r.family === "gw" ? "GuoWang" : "CentiSpace";
        if (r.kind === "noticed")
            rows.push([`new object ${when}`, `${fam} ${esc(r.name)} (${r.catnum}${r.cospar ? ", " + esc(r.cospar) : ""})`, "note",
                       "first seen in the catalogue"]);
        else if (r.kind === "confirmed")
            rows.push([`code found ${when}`, `${esc(r.name)} · PRN ${r.prn} (G2 ${r.g2_phase}) · re-checks ${esc(r.rechecks)} · ` +
                       `chance ${chance(r.chance_p)}${r.family === "gw" ? " · to the census" : ""}`, "good",
                       "confirmed by re-checks; the chance is that of noise passing the rule"]);
        else if (r.kind === "applied" || r.kind === "paired")
            rows.push([`pair ${r.kind === "applied" ? "added" : "found"} ${when}`, `${esc(r.name)} · pilot PRN ${r.pilot_prn} · ` +
                       `data PRN ${r.data_prn} · ${r.kind === "applied" ? "in cs_db as " + esc(r.group) : "not applied"}`, "good", r.note]);
        else
            rows.push([`code ${r.kind} ${when}`, `${esc(r.name)} · PRN ${r.prn} · not applied`, "note", r.note]);
    }
    return rows;
}

// The band the front end covers, with each tracked signal's carrier marked.
function bandBar(fe, app) {
    if (!fe.band_mhz) return "";
    const [lo, hi] = fe.band_mhz, span = hi - lo;
    // one label per carrier: the bands' names without their component suffix (L5-Q, L5-I -> L5)
    const seen = new Map();
    for (const c of app.cfg.chains || []) {
        const f = c.carrier_mhz;
        if (f == null || f < lo || f > hi) continue;
        const k = f.toFixed(2), name = (c.short || c.chain).replace(/-(Q|P|I|D|C|CM|CL)$/, "");
        const names = seen.get(k) || [];
        if (!names.includes(name)) names.push(name);
        seen.set(k, names);
    }
    const marks = [...seen.entries()].sort((a, b) => a[0] - b[0]).map(([f, names], i) => {
        const x = (f - lo) / span * 100;
        const anchor = x < 12 ? "transform:none" : x > 88 ? "transform:translateX(-100%)" : "";
        return `<i style="left:${x}%" title="${esc(names.join(", "))} · ${f} MHz"></i>` +
               `<span class="${i % 2 ? "lo" : "hi"}" style="left:${x}%;${anchor}">${esc(names.join(" · "))}</span>`;
    }).join("");
    return `<div class="band"><div class="bandbar">${marks}</div>
        <div class="bandends"><span>${fmt(lo, 1)} MHz</span><span>${fmt(fe.lo_mhz, 2)} MHz LO</span><span>${fmt(hi, 1)} MHz</span></div></div>`;
}

export function renderHealth(app) {
    const d = health;
    if (!d) return;
    const secs = sections(d, app);
    let worst = "good";
    for (const [, rows] of secs) for (const r of rows) if (RANK[r[2]] > RANK[worst]) worst = r[2];
    $("health-dot").className = "dot " + (worst === "good" ? "ok" : worst === "warn" ? "warnd" : "bad");
    $("health-btn").title = `receiver health: ${worst === "good" ? "all good" : worst === "warn" ? "something to look at" : "a problem"}`;
    const m = $("health-menu");
    if (m.hidden) return;
    m.innerHTML = `<div class="hhead"><b>Receiver health</b><span class="sub">${esc(app.cfg.name || "")}</span></div>` +
        bandBar(d.frontend || {}, app) +
        secs.map(([name, rows]) => `<h4>${esc(name)}</h4><table>${rows.map(([label, v, st, hint]) =>
            `<tr title="${esc(hint || "")}"><td><span class="hs ${st}"></span>${esc(label)}</td><td>${v}</td></tr>`).join("")}</table>`).join("");
}

export function wireHealth(app) {
    $("health-btn").addEventListener("click", e => {
        e.stopPropagation();
        const m = $("health-menu");
        m.hidden = !m.hidden;
        if (!m.hidden) $("pos-menu").hidden = true;
        renderHealth(app);
        if (!m.hidden) fetchHealth(app);
    });
    $("health-menu").addEventListener("click", e => e.stopPropagation());
    document.addEventListener("click", () => { $("health-menu").hidden = true; });
    fetchHealth(app);
    setInterval(() => { if (!$("health-menu").hidden) fetchHealth(app); }, 2000);
    setInterval(() => { if ($("health-menu").hidden) fetchHealth(app); }, 5000);
}
