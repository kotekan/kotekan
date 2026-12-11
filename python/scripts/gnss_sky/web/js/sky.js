// The sky hemisphere: zenith at the centre, the horizon at the rim (azimuthal equidistant).

import {SYSTEMS} from "./catalog.js";

const DEG = Math.PI / 180;
const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

function seededStars(n) {
    let s = 7;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    return Array.from({length: n}, () => [rnd(), rnd(), 0.2 + 0.8 * rnd() ** 3]);
}
const STARS = seededStars(260);

// A horizon mask's line: [az, el] at each 10-deg bin centre with a value (the gaps are bridged),
// each step cut into 2-deg pieces so the line follows the dome's curvature.
function maskLine(azs, els) {
    const pts = azs.map((az, i) => [az, els[i]]).filter(p => p[1] !== null && p[1] !== undefined);
    const out = [];
    for (let i = 0; i < pts.length; i++) {
        const [a0, e0] = pts[i], [a1raw, e1] = pts[(i + 1) % pts.length];
        const a1 = a1raw <= a0 ? a1raw + 360 : a1raw;
        const n = Math.max(1, Math.round((a1 - a0) / 2));
        for (let k = 0; k < n; k++) out.push([a0 + (a1 - a0) * k / n, e0 + (e1 - e0) * k / n]);
    }
    return out;
}

function rgba(hex, a) {
    const v = parseInt(hex.slice(1), 16);
    return `rgba(${v >> 16},${(v >> 8) & 255},${v & 255},${a})`;
}

export class SkyView {
    constructor(canvas) {
        this.canvas = canvas;
        this.ctx = canvas.getContext("2d");
        this.mirror = false;          // true: as seen looking up (east on the left)
        this.hits = [];
        this.resize();
        new ResizeObserver(() => this.resize()).observe(canvas);
    }

    resize() {
        const dpr = window.devicePixelRatio || 1;
        const r = this.canvas.getBoundingClientRect();
        this.w = r.width;
        this.h = r.height;
        this.canvas.width = Math.round(r.width * dpr);
        this.canvas.height = Math.round(r.height * dpr);
        this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        // The panels overlay the canvas; the dome sits in the space they leave.
        const pad = this.layout ? this.layout() : {l: 0, r: 0, t: 0, b: 0};
        const w = this.w - pad.l - pad.r, h = this.h - pad.t - pad.b;
        this.cx = pad.l + w / 2;
        this.cy = pad.t + h / 2;
        this.R = Math.max(40, Math.min(w, h) / 2 - 28);
    }

    project(az, el) {
        const r = this.R * (90 - el) / 90;
        const s = this.mirror ? -1 : 1;
        return [this.cx + s * r * Math.sin(az * DEG), this.cy - r * Math.cos(az * DEG)];
    }

    // frame: {sats: [{sat, az, el, nx, ny, live, pulse, rly, relay, ephq}], selected, hovered, t, arcs, showTracks}
    draw(f) {
        const c = this.ctx, R = this.R, cx = this.cx, cy = this.cy;
        c.clearRect(0, 0, this.w, this.h);
        this.drawDome(c, cx, cy, R);
        if (f.horizon) this.drawHorizon(c, f.horizon);
        if (f.showTracks) for (const v of f.sats) this.drawTrack(c, v, f);
        this.hits = [];
        this.labels = [];
        // untracked first, so live satellites draw on top; labels the other way round, so a
        // live satellite's label wins a collision
        const order = f.sats.slice().sort((a, b) => (!!a.live - !!b.live) || (a.sel - b.sel));
        for (const v of order) this.drawSat(c, v, f);
        for (let i = order.length - 1; i >= 0; i--) this.drawLabel(c, order[i]);
    }

    drawLabel(c, v) {
        if (v.sat.raising && !v.sel && !v.hov) return;
        const [x, y, s] = v.xys;
        c.font = (v.live ? "600 " : "") + "11px " + FONT;
        // the ephemeris-quality diamond (Layers) sits before the text and counts in its box
        const dw = v.ephq !== undefined ? 10 : 0;
        const w = c.measureText(v.label).width + dw, h = 12;
        const spots = [[s * 2.3, -s * 1.9 - h / 2], [s * 2.3, s * 1.9 - h / 2],
                       [-s * 2.3 - w, -s * 1.9 - h / 2], [-s * 2.3 - w, s * 1.9 - h / 2]];
        for (const [dx, dy] of spots) {
            const r = [x + dx, y + dy, w, h];
            const hit = this.labels.some(q => r[0] < q[0] + q[2] && q[0] < r[0] + r[2] &&
                                              r[1] < q[1] + q[3] && q[1] < r[1] + r[3]);
            if (hit && !(v.sel || v.hov)) continue;
            this.labels.push(r);
            c.textAlign = "left";
            c.textBaseline = "top";
            if (dw) {
                const qx = r[0] + 3.5, qy = r[1] + h / 2 - 0.5, q = 3.2;
                c.beginPath();
                c.moveTo(qx, qy - q);
                c.lineTo(qx + q, qy);
                c.lineTo(qx, qy + q);
                c.lineTo(qx - q, qy);
                c.closePath();
                const col = { fine: "61,220,151", coarse: "255,181,71" }[v.ephq];
                if (col) {
                    c.fillStyle = `rgba(${col},0.95)`;
                    c.fill();
                } else {
                    c.strokeStyle = "rgba(190,205,240,0.6)";
                    c.lineWidth = 1;
                    c.stroke();
                }
            }
            c.fillStyle = v.live ? "rgba(235,242,255,0.95)" : "rgba(190,205,240,0.5)";
            c.fillText(v.label, r[0] + dw, r[1]);
            return;
        }
    }

    drawDome(c, cx, cy, R) {
        const bg = c.createRadialGradient(cx, cy, R * 0.1, cx, cy, Math.hypot(this.w, this.h) / 1.6);
        bg.addColorStop(0, "#0b1430");
        bg.addColorStop(1, "#03050b");
        c.fillStyle = bg;
        c.fillRect(0, 0, this.w, this.h);
        // stars outside and faintly inside the dome
        for (const [u, v, m] of STARS) {
            const x = u * this.w, y = v * this.h;
            const inside = Math.hypot(x - cx, y - cy) < R;
            c.fillStyle = `rgba(200,215,255,${(inside ? 0.25 : 0.55) * m})`;
            c.fillRect(x, y, m > 0.7 ? 1.6 : 1, m > 0.7 ? 1.6 : 1);
        }
        const dome = c.createRadialGradient(cx, cy, 0, cx, cy, R);
        dome.addColorStop(0, "rgba(40,70,140,0.22)");
        dome.addColorStop(0.85, "rgba(25,45,100,0.20)");
        dome.addColorStop(1, "rgba(70,110,200,0.30)");
        c.fillStyle = dome;
        c.beginPath();
        c.arc(cx, cy, R, 0, 2 * Math.PI);
        c.fill();
        c.save();
        c.shadowColor = "rgba(110,160,255,0.6)";
        c.shadowBlur = 18;
        c.strokeStyle = "rgba(140,180,255,0.55)";
        c.lineWidth = 1.5;
        c.stroke();
        c.restore();
        c.strokeStyle = "rgba(140,170,255,0.13)";
        c.lineWidth = 1;
        c.setLineDash([3, 5]);
        for (const el of [30, 60]) {
            c.beginPath();
            c.arc(cx, cy, R * (90 - el) / 90, 0, 2 * Math.PI);
            c.stroke();
        }
        c.setLineDash([]);
        for (let az = 0; az < 360; az += 30) {
            const [x, y] = this.project(az, 0);
            c.beginPath();
            c.moveTo(cx, cy);
            c.lineTo(x, y);
            c.stroke();
        }
        c.strokeStyle = "rgba(160,190,255,0.35)";
        for (let az = 0; az < 360; az += 10) {
            const [x0, y0] = this.project(az, 0);
            const [x1, y1] = this.project(az, az % 30 ? 2 : 4);
            c.beginPath();
            c.moveTo(x0, y0);
            c.lineTo(x1, y1);
            c.stroke();
        }
        c.font = "600 13px " + FONT;
        c.textAlign = "center";
        c.textBaseline = "middle";
        for (const [lab, az] of [["N", 0], ["E", 90], ["S", 180], ["W", 270]]) {
            const [x, y] = this.project(az, -7);
            c.fillStyle = lab === "N" ? "rgba(255,200,120,0.9)" : "rgba(190,210,255,0.75)";
            c.fillText(lab, x, y);
        }
        c.font = "10px " + FONT;
        c.fillStyle = "rgba(170,190,240,0.45)";
        for (const el of [30, 60]) {
            const [x, y] = this.project(180, el);
            c.fillText(el + "°", x + 12, y - 6);
        }
    }

    // The measured horizon (the server's --horizon): where setting satellites lose lock, per
    // 10-deg azimuth bin. This receiver's own mask shades the ground below it, and the sky just
    // above it by how far the signal there falls below its level at 25-35 deg; the other
    // antenna's mask is a dashed line.
    drawHorizon(c, h) {
        const key = [this.w, this.h, this.R, this.cx, this.cy, this.mirror].join();
        if (h !== this.hzDoc || key !== this.hzKey) {
            this.hzDoc = h;
            this.hzKey = key;
            this.hzImg = this.renderGround(h);
        }
        if (this.hzImg) c.drawImage(this.hzImg, 0, 0, this.w, this.h);
        const names = Object.keys(h.sources);
        names.forEach((name, n) => {
            const line = maskLine(h.az_deg, h.sources[name].mask_el_deg);
            if (line.length < 3) return;
            const own = name === h.own;
            c.beginPath();
            line.forEach(([az, el], i) => {
                const [x, y] = this.project(az, el);
                if (i) c.lineTo(x, y); else c.moveTo(x, y);
            });
            c.closePath();
            c.strokeStyle = own ? "rgba(255,196,120,0.85)" : "rgba(150,205,255,0.6)";
            c.lineWidth = own ? 1.6 : 1.2;
            c.setLineDash(own ? [] : [5, 4]);
            c.stroke();
            c.setLineDash([]);
            // the name over the line's highest point, the second line's 40 deg on
            const top = line.reduce((a, b) => (b[1] > a[1] ? b : a));
            const az = top[0] + 40 * n;
            const el = line.reduce((a, b) => (Math.abs(b[0] - az % 360) < Math.abs(a[0] - az % 360) ? b : a))[1];
            const [x, y] = this.project(az, el + 3);
            c.font = "10px " + FONT;
            c.textAlign = "center";
            c.textBaseline = "middle";
            c.fillStyle = own ? "rgba(255,206,140,0.85)" : "rgba(160,210,255,0.7)";
            c.fillText(name === "chord" ? "CHORD horizon" : name + " horizon", x, y);
        });
    }

    // The own mask's ground and the weakened band above it, drawn once per size.
    renderGround(h) {
        const src = h.sources[h.own];
        if (!src) return null;
        const dpr = window.devicePixelRatio || 1;
        const img = document.createElement("canvas");
        img.width = Math.round(this.w * dpr);
        img.height = Math.round(this.h * dpr);
        const g = img.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        // the ground: between the rim (el 0) and the mask
        g.beginPath();
        g.arc(this.cx, this.cy, this.R, 0, 2 * Math.PI);
        maskLine(h.az_deg, src.mask_el_deg).forEach(([az, el], i) => {
            const [x, y] = this.project(az, el);
            if (i) g.lineTo(x, y); else g.moveTo(x, y);
        });
        g.closePath();
        g.fillStyle = "rgba(34,24,12,0.6)";
        g.fill("evenodd");
        // above the mask: each 10 x 0.5 deg cell darkened by its level's shortfall
        const dEl = h.el_deg[1] - h.el_deg[0];
        h.az_deg.forEach((az, i) => {
            const mask = src.mask_el_deg[i];
            h.el_deg.forEach((el, j) => {
                const db = src.rel_db[i][j];
                if (db === null || mask === null || el < mask || el - mask > 15 || db > -1.5) return;
                g.beginPath();
                for (const [a, e] of [[az - 5, el - dEl / 2], [az, el - dEl / 2], [az + 5, el - dEl / 2],
                                      [az + 5, el + dEl / 2], [az, el + dEl / 2], [az - 5, el + dEl / 2]]) {
                    const [x, y] = this.project(a, e);
                    g.lineTo(x, y);
                }
                g.closePath();
                g.fillStyle = `rgba(34,24,12,${Math.min(0.5, -db / 30).toFixed(3)})`;
                g.fill();
            });
        });
        return img;
    }

    drawTrack(c, v, f) {
        const tr = v.sat.track;
        if (!tr) return;
        const col = SYSTEMS[v.sat.sys].color;
        const arcs = f.arcs[v.arcKey] || [];
        const inArc = t => arcs.some(a => t >= a[0] - 30 && t <= a[1] + 30);
        const sel = v.sel || v.hov;
        let prev = null;
        for (const p of tr.pts) {
            if (p[1] == null || p[2] < -1) { prev = null; continue; }
            const xy = this.project(p[1], p[2]);
            if (prev) {
                const tm = (prev[0] + p[0]) / 2;
                const past = tm <= f.t;
                const locked = past && f.live && inArc(tm);
                c.beginPath();
                c.moveTo(prev[1][0], prev[1][1]);
                c.lineTo(xy[0], xy[1]);
                if (locked) {
                    c.strokeStyle = rgba(col, sel ? 0.95 : 0.7);
                    c.lineWidth = sel ? 3 : 2.2;
                    c.setLineDash([]);
                } else {
                    c.strokeStyle = rgba(col, (sel ? 0.6 : 0.16) * (past ? 1 : 0.8));
                    c.lineWidth = sel ? 1.6 : 1;
                    c.setLineDash(past ? [] : [2, 4]);
                }
                c.stroke();
            }
            prev = [p[0], xy];
        }
        c.setLineDash([]);
    }

    drawSat(c, v, f) {
        const {sat} = v;
        const [x, y] = this.project(v.az, v.el);
        const col = SYSTEMS[sat.sys].color;
        const leo = sat.orbit === "LEO";
        const live = v.live;
        // GuoWang (LEO) a little larger than the MEO/GEO satellites: near, fast and the focus
        const s = (leo ? 5.0 : 4.4) * (live ? 1.15 : 0.85) * (v.sel || v.hov ? 1.25 : 1)
                  * (sat.raising ? 0.6 : 1);
        // heading on screen, from the position a little later (a GEO keeps its panels level)
        let ang = -Math.PI / 2;
        if (v.nx != null) {
            const [x2, y2] = this.project(v.nx, v.ny);
            ang = Math.atan2(y2 - y, x2 - x);
        }
        if (live && live.present) {
            const k = Math.max(0.15, Math.min(1, ((live.cn0 || 30) - 25) / 22));
            const g = c.createRadialGradient(x, y, 0, x, y, s * 5);
            g.addColorStop(0, rgba(col, 0.55 * k));
            g.addColorStop(1, rgba(col, 0));
            c.fillStyle = g;
            c.beginPath();
            c.arc(x, y, s * 5, 0, 2 * Math.PI);
            c.fill();
        }
        if (v.pulse) {
            const ph = (performance.now() / 1600 + v.pulseOff) % 1;
            c.strokeStyle = rgba(col, 0.7 * (1 - ph));
            c.lineWidth = 1.2;
            c.beginPath();
            c.arc(x, y, s * (1.6 + 3.2 * ph), 0, 2 * Math.PI);
            c.stroke();
        }
        const a = live ? (live.present ? 1 : 0.75) : sat.raising ? 0.35 : 0.55;
        c.save();
        c.translate(x, y);
        c.rotate(ang + Math.PI / 2);
        c.globalAlpha = a;
        // solar panels across the direction of travel
        c.fillStyle = live ? "#16244a" : "#101a33";
        c.strokeStyle = col;
        c.lineWidth = 1;
        for (const sgn of [-1, 1]) {
            c.beginPath();
            c.rect(sgn > 0 ? s * 0.85 : -s * 2.6, -s * 0.5, s * 1.75, s);
            c.fill();
            c.stroke();
            c.beginPath();
            c.moveTo(sgn * s * 1.72, -s * 0.5);
            c.lineTo(sgn * s * 1.72, s * 0.5);
            c.stroke();
        }
        const quiet = sat.silent && !(live && live.present);
        if (quiet) {
            c.strokeRect(-s * 0.65, -s * 0.65, s * 1.3, s * 1.3);  // a hollow body
        } else {
            c.fillStyle = col;
            c.fillRect(-s * 0.65, -s * 0.65, s * 1.3, s * 1.3);
        }
        c.restore();
        if (quiet || sat.raising || v.odd) {
            // a badge off the end of the body, along the direction of travel (the panels lie
            // across it), on the end lower on screen and so away from the labels at the upper
            // right; left on a tie. Level whatever the heading.
            const r = Math.max(3.5, s * 0.8);
            const ux = Math.cos(ang), uy = Math.sin(ang);
            const sg = (uy - 0.3 * ux) >= 0 ? 1 : -1;
            const d = s * 0.65 + r + 2.5;
            const bx = x + sg * ux * d, by = y + sg * uy * d;
            c.lineWidth = 1.2;
            c.beginPath();
            if (sat.raising) {
                // still raising its orbit: an up chevron
                c.strokeStyle = "rgba(200,200,220,0.55)";
                c.moveTo(bx - r * 0.8, by + r * 0.4);
                c.lineTo(bx, by - r * 0.5);
                c.lineTo(bx + r * 0.8, by + r * 0.4);
            } else if (!quiet) {
                // an exception in its constellation (--oddballs): an asterisk
                c.strokeStyle = "rgba(255,200,90,0.9)";
                for (const k of [0, 1, 2]) {
                    const a = Math.PI / 2 + k * Math.PI / 3;
                    c.moveTo(bx - r * Math.cos(a), by - r * Math.sin(a));
                    c.lineTo(bx + r * Math.cos(a), by + r * Math.sin(a));
                }
            } else {
                // silent during its last pass: "no signal"
                c.strokeStyle = "rgba(235,150,150,0.7)";
                c.arc(bx, by, r, 0, 2 * Math.PI);
                c.moveTo(bx - r * 0.707, by + r * 0.707);
                c.lineTo(bx + r * 0.707, by - r * 0.707);
            }
            c.stroke();
        }
        if (v.sel) {
            // the ring breathes and sends a ping outward every 1.6 s, so the eye finds it
            const ph = (performance.now() / 1600) % 1, w = Math.cos(2 * Math.PI * ph);
            c.strokeStyle = `rgba(255,255,255,${0.8 + 0.15 * w})`;
            c.lineWidth = 1.5;
            c.beginPath();
            c.arc(x, y, s * (3.1 + 0.3 * w), 0, 2 * Math.PI);
            c.stroke();
            const e = 1 - (1 - ph) * (1 - ph);
            c.strokeStyle = `rgba(255,255,255,${0.7 * (1 - e)})`;
            c.lineWidth = 2 - e;
            c.beginPath();
            c.arc(x, y, s * (3.4 + 5 * e), 0, 2 * Math.PI);
            c.stroke();
        }
        if (v.rly) {  // relayed by the selected GuoWang satellite in the last 10 min
            c.save();
            c.strokeStyle = "rgba(127,178,255,0.5)";
            c.lineWidth = 1.2;
            c.setLineDash([3, 4]);
            c.lineDashOffset = -performance.now() / 120;
            c.beginPath();
            c.arc(x, y, s * 3.6, 0, 2 * Math.PI);
            c.stroke();
            c.restore();
        }
        if (v.relay != null) {
            // a relayed orbit and clock for it just arrived: a badge pops, holds and fades, off
            // the end of the body opposite the status badge (or on its end if it has none)
            const ph = v.relay;
            const k = ph < 0.12 ? 0.5 + 0.8 * ph / 0.12 : ph < 0.25 ? 1.3 - 0.3 * (ph - 0.12) / 0.13 : 1;
            const al = ph < 0.7 ? 1 : (1 - ph) / 0.3;
            const r = Math.max(3.8, s * 0.85) * k;
            const ux = Math.cos(ang), uy = Math.sin(ang);
            const sg = ((uy - 0.3 * ux) >= 0 ? 1 : -1) * (quiet || sat.raising ? -1 : 1);
            const d = s * 0.65 + Math.max(3.8, s * 0.85) + 2.5;
            const bx = x + sg * ux * d, by = y + sg * uy * d;
            c.fillStyle = `rgba(127,178,255,${0.95 * al})`;
            c.beginPath();
            c.arc(bx, by, r, 0, 2 * Math.PI);
            c.fill();
            c.strokeStyle = `rgba(255,255,255,${0.9 * al})`;  // an inbound arrow
            c.lineWidth = 1.2;
            c.beginPath();
            c.moveTo(bx, by - r * 0.55);
            c.lineTo(bx, by + r * 0.5);
            c.moveTo(bx - r * 0.45, by + r * 0.05);
            c.lineTo(bx, by + r * 0.5);
            c.lineTo(bx + r * 0.45, by + r * 0.05);
            c.stroke();
        }
        if (v.hl) {  // pointed at from the card or the message pane
            c.save();
            c.strokeStyle = "rgba(127,178,255,0.95)";
            c.lineWidth = 2;
            c.setLineDash([4, 3]);
            c.lineDashOffset = -performance.now() / 60;
            c.beginPath();
            c.arc(x, y, s * 4.2, 0, 2 * Math.PI);
            c.stroke();
            c.restore();
        }
        v.xys = [x, y, s];
        this.hits.push([x, y, v]);
    }

    hitTest(px, py) {
        let best = null, bd = 16;
        for (const [x, y, v] of this.hits) {
            const d = Math.hypot(px - x, py - y);
            if (d < bd) { bd = d; best = v; }
        }
        return best;
    }
}
