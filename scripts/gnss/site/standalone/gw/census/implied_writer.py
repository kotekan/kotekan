"""The site's implied list (gw/gw_implied.json, read by the site gw_ephem_table.py --sweep), kept by
the census (SPEC.md section 5.2). The census's own entries carry "by": "census"; hand entries are
never removed, only flagged where the slot rule disagrees. Without --apply-implied nothing but the
plan (proposals/gw_implied_next.json) is written.
"""
import hashlib
import json
import os
import shutil
import time

from census_inputs import iso

# GuoWang satellites switch on and off regularly (KV 12-10), so an entry is never dropped for being
# unheard: the site tries every predicted code on every pass and the census records each pass.
ABOUT = (" Entries with \"by\": \"census\" are kept by the site census (gw_census.py): an on-station, placed object "
         "with a unique slot-rule code and no library code, its PRN searched; removed when the code is measured, "
         "the prediction stops being unique, or the object leaves its station or slot. An unheard entry stays.")


def plan(current, slots, lib, sats, gw_prns, theta_unknown_us, now):
    """(next list, events). current: the implied list as read; slots: census_inputs.slots();
    lib: the library's satellites; sats: the census state per satellite (theta); gw_prns: the PRNs the site searches."""
    cur = current.get("satellites", {})
    nxt = {n: dict(e) for n, e in cur.items()}
    events = []
    if not slots:
        return dict(current), events  # no slot rule output: change nothing
    for name, s in sorted(slots.items()):
        unique = s["status"] in ("predicted", "forced") and s["g2"] is not None
        lib_g2 = (lib.get(name) or {}).get("g2_phase")
        ok = s.get("on_station") and s.get("placed")
        mine = cur.get(name, {}).get("by") == "census"
        if name in cur and not mine:
            if unique and cur[name].get("g2_phase") != s["g2"]:
                events.append(dict(kind="implied_disagree", sat=name, hand_g2=cur[name].get("g2_phase"), slot_g2=s["g2"]))
            continue
        st = sats.get(name, {})
        why = None
        if lib_g2 is not None:
            why = "code measured"
        elif not unique:
            why = "prediction not unique"
        elif not ok:
            why = "off station or unplaced"
        elif s["g2"] + 1 not in gw_prns:
            if not st.get("flag_site_prn"):
                events.append(dict(kind="flag_site_prn", sat=name, prn=s["g2"] + 1))
            why = "PRN not searched"
        if why is not None:
            if mine:
                del nxt[name]
                events.append(dict(kind="implied_remove", sat=name, g2=cur[name].get("g2_phase"), why=why))
            continue
        th = (st.get("theta") or [[None, None]])[-1][1]
        entry = dict(g2_phase=int(s["g2"]), plane=s.get("unit"), slot=s.get("slot"),
                     status=(lib.get(name) or {}).get("status", "not in library"),
                     theta_us=round(th, 3) if th is not None else theta_unknown_us, by="census",
                     since=cur.get(name, {}).get("since") or iso(now),
                     basis="slot rule %s code, %s slot %s" % (s["status"], s.get("unit"), s.get("slot")))
        if not mine or {k: v for k, v in cur[name].items() if k != "since"} != {k: v for k, v in entry.items() if k != "since"}:
            events.append(dict(kind="implied_add" if not mine else "implied_update", sat=name, g2=entry["g2_phase"]))
        nxt[name] = entry
    for name in [n for n, e in cur.items() if e.get("by") == "census" and n not in slots]:
        del nxt[name]
        events.append(dict(kind="implied_remove", sat=name, g2=cur[name].get("g2_phase"), why="no slot-rule row"))
    about = current.get("about", "")
    if ABOUT.strip() not in about:
        about += ABOUT
    return dict(about=about, satellites=dict(sorted(nxt.items()))), events


def strip_since(lst):
    """The list's satellites without 'since' (a new entry's since is the run's own time)."""
    return {n: {k: v for k, v in e.items() if k != "since"} for n, e in (lst.get("satellites") or {}).items()}


def plan_hash(nxt):
    """A plan's identity: its about and satellites, 'since' left out."""
    return hashlib.sha1(json.dumps([nxt.get("about"), strip_since(nxt)], sort_keys=True).encode()).hexdigest()[:12]


def write_atomic(path, obj):
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def apply(path, nxt, history_dir, keep=50):
    """Write the list (tmp + rename), keeping the previous file in history_dir (newest keep)."""
    os.makedirs(history_dir, exist_ok=True)
    if os.path.exists(path):
        shutil.copy2(path, os.path.join(history_dir, "gw_implied_%s.json" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
        old = sorted(os.listdir(history_dir))
        for f in old[:-keep]:
            os.remove(os.path.join(history_dir, f))
    write_atomic(path, nxt)
