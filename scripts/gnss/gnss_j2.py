#!/usr/bin/env python3
"""Build and check config/chord/gnss.j2, the CHORD GNSS node template choco renders.

    gnss_j2.py build  <dir> [--vars vars.yaml]   # write gnss.j2, gnss_nodes.j2, gnss_<node>.j2
                                                 # (gnss.j2 alone when the node configs match)
    gnss_j2.py verify <dir> [--vars vars.yaml]   # render each gnss_<node>.j2 and diff it

<dir> holds gen_chord_gnss_config.py's node configs, chord_gnss_<node>_multi.yaml (gnss-broker
`scripts/gnss/gen_fleet.py config/gnss_fleet_chord.yaml --preview-dir <dir>`).

The template is the stock config/chord/pathfinder.j2 (included, so the stock half stays the
stock template) followed by the GNSS branch:
  - leaves equal on every node are written literally in gnss.j2;
  - the node name and fleet slot are computed in Jinja from `node` (search ports, file names,
    telemetry instance, lane-plan node);
  - the rest follows from the node's two combs (channel lists, row layouts, the narrow chains a
    comb carries) and is looked up in gnss_nodes.j2, which this script GENERATES from the
    generator's output and keys by node (each node holds its own comb pair).
Stock blocks the GNSS branch extends (run_n2k, run_send_voltage, ...) are restated whole after
the include: YAML keeps the last of a repeated key, as the CSafeLoader choco and kotekan use.
The EOP table and bad_inputs are not written: choco pushes them at runtime, as to a stock node.

Each node's wrapper, config/chord/gnss_<node>.j2, is one line that sets `node` and includes
gnss.j2. It must sit in chord/ beside pathfinder.j2: choco and kotekan resolve includes from
the including config's own directory (then the library root), and pathfinder.j2 includes
common.j2 etc. by bare name.
"""
import argparse
import json
import os
import sys

import jinja2
import yaml
from jinja2.sandbox import ImmutableSandboxedEnvironment

try:
    from yaml import CSafeLoader as _Loader
except ImportError:  # pragma: no cover
    from yaml import SafeLoader as _Loader

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.normpath(os.path.join(HERE, "..", "..", "config"))
CHORD = os.path.join(CONFIG, "chord")

# The fleet list, in slot order (gnss-broker config/gnss_fleet_chord.yaml nodes:). A node's
# slot sets its search ports: 11040 + 2 * slot + gpu.
FLEET = ["cx19", "cx27", "cx42", "cx43", "cx44", "cx51", "cx47", "cx52"]

# Leaves a stock node receives by REST at runtime (choco's eop job, bffs via choco), which the
# generator fetches at generation time. They come from the stock template here.
LIVE = [
    ("earth_rotation_data", "earth_orientation_parameter_table"),
    ("updatable_config", "bad_inputs", "bad_inputs"),
    ("updatable_config", "bad_inputs", "start_time"),
    ("updatable_config", "bad_inputs", "update_id"),
]

ABSENT = object()


def yload(text):
    return yaml.load(text, Loader=_Loader)


class _NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def ydump(obj):
    return yaml.dump(
        obj,
        Dumper=_NoAliasDumper,
        default_flow_style=None,
        sort_keys=True,
        width=1 << 30,
    )


def ykey(k):
    s = ydump(k).strip()
    if s.endswith("\n..."):
        s = s[: -len("\n...")]
    return s.replace("\n...", "")


def choco_env(config_path, root):
    """choco's environment for a node whose config is <root>/<config_path>
    (choco/state.py Node._make_env): the config's own directory, then the root."""
    own = os.path.join(root, os.path.dirname(config_path))
    dirs = [own, root] if os.path.normpath(own) != os.path.normpath(root) else [own]
    return ImmutableSandboxedEnvironment(
        loader=jinja2.FileSystemLoader(dirs), autoescape=False
    )


def choco_render(config_path, root, tvars):
    """A library config rendered and parsed as choco renders it (Node.render)."""
    with open(os.path.join(root, config_path)) as fh:
        text = fh.read()
    return yload(choco_env(config_path, root).from_string(text).render(tvars))


def load_vars(path):
    if not path:
        return {}
    with open(path) as fh:
        return yload(fh) or {}


def mask_live(cfg):
    """A copy of cfg without the live leaves."""
    import copy

    c = copy.deepcopy(cfg)
    for p in LIVE:
        d = c
        for k in p[:-1]:
            d = d.get(k, {}) if isinstance(d, dict) else {}
        if isinstance(d, dict):
            d.pop(p[-1], None)
    return c


def stock_live(cfg, stock):
    """A copy of cfg whose live leaves hold the stock template's initial values.

    A restated updatable_config (the GNSS stages' own gnss_bad_inputs block sits beside choco's)
    must not freeze a pushed bad_inputs list into the template: the node starts from the stock
    initial values, as it does today, and choco's next push replaces them."""
    import copy

    c = copy.deepcopy(cfg)
    for p in LIVE:
        d, s = c, stock
        for k in p[:-1]:
            d = d.get(k, {}) if isinstance(d, dict) else {}
            s = s.get(k, {}) if isinstance(s, dict) else {}
        if isinstance(d, dict) and isinstance(s, dict) and p[-1] in s:
            d[p[-1]] = copy.deepcopy(s[p[-1]])
    return c


# --- the template builder --------------------------------------------------------------------


def jlit(v):
    """v as a Jinja literal."""
    if v is None:
        return "none"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(jlit(e) for e in v) + "]"
    if isinstance(v, dict):
        return (
            "{"
            + ", ".join("%s: %s" % (json.dumps(str(k)), jlit(e)) for k, e in v.items())
            + "}"
        )
    raise TypeError(type(v))


def json_roundtrips(v):
    """Whether tojson's text of v parses back to v under YAML 1.1 (1e-05 does not)."""
    try:
        return yload(json.dumps(v, sort_keys=True)) == v
    except yaml.YAMLError:
        return False


class Builder:
    def __init__(self, refs):
        self.refs = refs  # node -> config
        self.nodes = list(refs)
        self.table = {n: {"present": [], "v": {}} for n in self.nodes}
        self.n_literal = self.n_node = self.n_table = 0
        # the GNSS rows each node runs: which narrow chains its combs carry
        self.rows = {
            n: sorted(k for g in (0, 1) for k in r["gnss%d_combine" % g]["chains"])
            for n, r in refs.items()
        }
        for n in self.nodes:
            self.table[n]["rows"] = self.rows[n]
        self.all_rows = sorted(set().union(*self.rows.values()))

    def row_for(self, path, present, among):
        """The GNSS row (gnss<g>_<chain>) whose presence decides this key, if one does: a
        path component that is the row or starts with it, on exactly the nodes that have it.
        """
        best = None
        for comp in map(str, path):
            for r in self.all_rows:
                if (comp == r or comp.startswith(r + "_")) and {
                    n for n in among if r in self.rows[n]
                } == present:
                    if best is None or len(r) > len(best):
                        best = r
        return best

    def lookup(self, path, vals):
        key = "/".join(map(str, path))
        raw = not all(json_roundtrips(v) for v in vals.values())
        for n, v in vals.items():
            assert key not in self.table[n]["v"], key
            self.table[n]["v"][key] = (
                ydump(v).strip().removesuffix("\n...") if raw else v
            )
        self.n_table += 1
        if raw:
            return "{{ N.v[%s] }}" % json.dumps(key)
        return "{{ N.v[%s] | tojson }}" % json.dumps(key)

    def scalar(self, path, vals):
        """The Jinja text for a leaf that differs between nodes."""
        vs = list(vals.items())
        if all(isinstance(v, str) for _, v in vs):
            subs = {v.replace(n, "\x00") for n, v in vs}
            if len(subs) == 1 and "\x00" in next(iter(subs)):
                self.n_node += 1
                return self._node_str(next(iter(subs)).split("\x00"))
        if all(isinstance(v, int) and not isinstance(v, bool) for _, v in vs):
            for b in (2, 1):
                base = {v - b * FLEET.index(n) for n, v in vs}
                if len(base) == 1:
                    self.n_node += 1
                    return "{{ %d + %d * slot }}" % (base.pop(), b)
        return self.lookup(path, vals)

    @staticmethod
    def _node_str(parts):
        # a double-quoted YAML string; node names are [a-z0-9] and need no escaping
        return "".join(
            [json.dumps(parts[0])[:-1]]
            + ["{{ node }}" + json.dumps(p)[1:-1] for p in parts[1:]]
            + ['"']
        )

    def literal(self, key, v, ind):
        text = ydump({key: v})
        if text.startswith("{"):  # a flow leaf: write it inline after the key
            text = ykey(key) + ": " + ykey(v) + "\n"
        if any(t in text for t in ("{{", "{%", "{#")):
            text = "{% raw %}" + text + "{% endraw %}"
        self.n_literal += 1
        return [" " * ind + line for line in text.rstrip("\n").split("\n")]

    def mapping_key(self, key, vals, ind, path):
        """Lines for `key: value` in a mapping at indent ind; vals node -> value or ABSENT."""
        present = [n for n in vals if vals[n] is not ABSENT]
        lines = []
        if len(present) < len(vals):
            row = self.row_for(path, set(present), set(vals))
            if row:
                cond = "%s in N.rows" % json.dumps(row)
            else:
                pkey = "/".join(map(str, path))
                for n in present:
                    self.table[n]["present"].append(pkey)
                cond = "%s in N.present" % json.dumps(pkey)
            lines.append(" " * ind + "{%% if %s %%}" % cond)
            body = self.value(key, {n: vals[n] for n in present}, ind, path)
            return lines + body + [" " * ind + "{% endif %}"]
        return self.value(key, vals, ind, path)

    def value(self, key, vals, ind, path):
        vs = list(vals.values())
        if all(v == vs[0] for v in vs):
            return self.literal(key, vs[0], ind)
        if all(isinstance(v, dict) for v in vs):
            lines = [" " * ind + ykey(key) + ":"]
            keys = sorted(set().union(*vs), key=str)
            for k in keys:
                lines += self.mapping_key(
                    k,
                    {n: v.get(k, ABSENT) for n, v in vals.items()},
                    ind + 4,
                    path + (k,),
                )
            return lines
        if (
            all(isinstance(v, list) for v in vs)
            and len({len(v) for v in vs}) == 1
            and all(isinstance(e, dict) for v in vs for e in v)
        ):
            lines = [" " * ind + ykey(key) + ":"]
            for i in range(len(vs[0])):
                items = {n: v[i] for n, v in vals.items()}
                iv = list(items.values())
                if all(e == iv[0] for e in iv):
                    text = ydump([iv[0]]).rstrip("\n").split("\n")
                    lines += [" " * (ind + 2) + t for t in text]
                    self.n_literal += 1
                    continue
                lines.append(" " * (ind + 2) + "-")
                keys = sorted(set().union(*iv), key=str)
                for k in keys:
                    lines += self.mapping_key(
                        k,
                        {n: e.get(k, ABSENT) for n, e in items.items()},
                        ind + 4,
                        path + (i, k),
                    )
            return lines
        return [" " * ind + ykey(key) + ": " + self.scalar(path, vals)]

    def build(self, stock):
        keys = sorted(set().union(*[set(r) for r in self.refs.values()]))
        restated, gnss = [], []
        for k in keys:
            vals = {n: r.get(k, ABSENT) for n, r in self.refs.items()}
            if k in stock:
                ms = mask_live({k: stock[k]})[k]
                if all(
                    v is not ABSENT and mask_live({k: v})[k] == ms
                    for v in vals.values()
                ):
                    continue  # stock, from the include (live leaves from choco's pushes)
                assert k != "earth_rotation_data", k
                if k == "updatable_config":
                    vals = {
                        n: v if v is ABSENT else stock_live({k: v}, stock)[k]
                        for n, v in vals.items()
                    }
                restated += self.mapping_key(k, vals, 0, (k,)) + [""]
            else:
                gnss += self.mapping_key(k, vals, 0, (k,)) + [""]
        missing = [k for k in stock if any(k not in r for r in self.refs.values())]
        assert not missing, "stock keys the generator drops: %s" % missing
        return restated, gnss


HEADER = """\
{#-
  CHORD GNSS node config: the stock pathfinder.j2 plus the GNSS branch.

  Rendered through a one-line per-node wrapper, chord/gnss_<node>.j2, that sets `node`.
  Per-node data (the node's combs: channel lists, row layouts, which narrow chains exist) is
  in gnss_nodes.j2, GENERATED by scripts/gnss/gnss_j2.py from gnss-broker's
  config/gen_chord_gnss_config.py; regenerate both files when a chain or a comb changes.
  This file is GENERATED by the same script; do not hand-edit.
-#}
{%- import "gnss_nodes.j2" as gnss -%}
{%- if node is not defined or node not in gnss.nodes -%}
gnss.j2: node "{{ node }}" is not in gnss_nodes.j2: [
{%- endif -%}
{%- set N = gnss.nodes[node] -%}
{%- set slot = gnss.fleet.index(node) %}
{% include "pathfinder.j2" %}

"""

# When the node configs are identical, gnss.j2 is the config of every node: no wrapper, no table.
HEADER_SINGLE = """\
{#-
  CHORD GNSS node config: the stock pathfinder.j2 plus the GNSS branch, the same on every node
  (each node names itself from its hostname). Choco renders it for the whole cx group.
  This file is GENERATED by scripts/gnss/gnss_j2.py from gnss-broker's
  config/gen_chord_gnss_config.py (--single-config); do not hand-edit.
-#}
{% include "pathfinder.j2" %}

"""


def cmd_build(args):
    refs = {}
    for n in FLEET:
        with open(os.path.join(args.dir, "chord_gnss_%s_multi.yaml" % n)) as fh:
            refs[n] = yload(fh)
    tvars = load_vars(args.vars)
    stock = yload(
        jinja2.Environment(loader=jinja2.FileSystemLoader(CHORD))
        .get_template("pathfinder.j2")
        .render(tvars)
    )
    b = Builder(refs)
    restated, gnss = b.build(stock)
    single = b.n_node == 0 and b.n_table == 0
    out = [(HEADER_SINGLE if single else HEADER).rstrip("\n"), ""]
    out += [
        "# Stock blocks the GNSS branch extends, restated whole: YAML keeps the last of a",
        "# repeated key.",
        "",
    ]
    out += restated
    out += ["# The GNSS branch.", ""] + gnss
    with open(os.path.join(CHORD, "gnss.j2"), "w") as fh:
        fh.write("\n".join(out).rstrip("\n") + "\n")
    for n in ["nodes"] + (FLEET if single else []):
        f = os.path.join(CHORD, "gnss_%s.j2" % n)
        if single and os.path.exists(f):
            os.remove(f)
    if single:
        print("gnss.j2: one config for every node, %d literal subtrees; %d restated stock lines"
              % (b.n_literal, len(restated)))
        return
    with open(os.path.join(CHORD, "gnss_nodes.j2"), "w") as fh:
        fh.write(
            "{#- GENERATED by scripts/gnss/gnss_j2.py from gen_chord_gnss_config.py's node\n"
            "    configs: per-node values of chord/gnss.j2. rows: the GNSS rows the node runs (the\n"
            "    narrow chains its combs carry); present: other optional keys it has; v: values\n"
            "    that follow from its combs. -#}\n"
        )
        fh.write("{%% set fleet = %s %%}\n" % jlit(FLEET))
        fh.write("{% set nodes = {\n")
        for i, n in enumerate(FLEET):
            t = b.table[n]
            fh.write("%s: {\n" % json.dumps(n))
            fh.write('  "rows": %s,\n' % jlit(t["rows"]))
            fh.write('  "present": %s,\n' % jlit(t["present"]))
            fh.write('  "v": {\n')
            items = list(t["v"].items())
            for j, (k, v) in enumerate(items):
                fh.write(
                    "    %s: %s%s\n"
                    % (json.dumps(k), jlit(v), "," if j + 1 < len(items) else "")
                )
            fh.write("  }\n}%s\n" % ("," if i + 1 < len(FLEET) else ""))
        fh.write("} %}\n")
    for n in FLEET:
        with open(os.path.join(CHORD, "gnss_%s.j2" % n), "w") as fh:
            fh.write('{%% set node = "%s" %%}{%% include "gnss.j2" %%}\n' % n)
    print(
        "gnss.j2: %d literal subtrees, %d node/slot expressions, %d table lookups; "
        "%d restated stock lines" % (b.n_literal, b.n_node, b.n_table, len(restated))
    )


# --- verification ----------------------------------------------------------------------------


def leaf_diff(a, b, path=(), out=None):
    if out is None:
        out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a:
                out.append(("only in reference", path + (k,)))
            elif k not in b:
                out.append(("only in render", path + (k,)))
            else:
                leaf_diff(a[k], b[k], path + (k,), out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            leaf_diff(x, y, path + (i,), out)
    elif type(a) is not type(b) or a != b:
        out.append(("differs", path))
    return out


def count_leaves(x):
    if isinstance(x, dict):
        return sum(count_leaves(v) for v in x.values())
    if isinstance(x, list) and any(isinstance(e, (dict, list)) for e in x):
        return sum(count_leaves(v) for v in x)
    return 1


def cmd_verify(args):
    tvars = load_vars(args.vars)
    bad = 0
    print("%-6s %8s %6s  %s" % ("node", "leaves", "diffs", "live leaves (allowed)"))
    for n in FLEET:
        with open(os.path.join(args.dir, "chord_gnss_%s_multi.yaml" % n)) as fh:
            ref = yload(fh)
        w = "chord/gnss_%s.j2" % n
        if not os.path.exists(os.path.join(CONFIG, w)):
            w = "chord/gnss.j2"  # one config for every node
        got = choco_render(w, CONFIG, tvars)
        diffs = leaf_diff(got, ref)
        live = [d for d in diffs if d[1] in LIVE]
        rest = [d for d in diffs if d[1] not in LIVE]
        print(
            "%-6s %8d %6d  %s"
            % (n, count_leaves(ref), len(rest), ", ".join("/".join(d[1]) for d in live))
        )
        for kind, p in rest[:20]:
            print("    %s: %s" % (kind, "/".join(map(str, p))))
        bad += len(rest)
    # A restated stock block hides a later change to it in pathfinder.j2: list the stock
    # leaves a render drops (a key only in the stock render) as a drift check.
    stock = choco_render("chord/pathfinder.j2", CONFIG, tvars)
    dropped = [
        "/".join(map(str, p))
        for kind, p in leaf_diff(got, stock)
        if kind == "only in reference" and p[0] in got
    ]
    print(
        "stock leaves the restated blocks drop: %d %s"
        % (len(dropped), " ".join(dropped[:10]))
    )
    bad += len(dropped)
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=("build", "verify"))
    ap.add_argument("dir", help="directory of chord_gnss_<node>_multi.yaml")
    ap.add_argument("--vars", help="choco's vars.yaml (a copy); default: none")
    args = ap.parse_args()
    return cmd_build(args) if args.cmd == "build" else cmd_verify(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
