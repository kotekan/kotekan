"""The receiver position, from the first block with lat/lon/alt in the broker yaml
($GNSS_SITE_YAML, default the gx10's bladerf/broker/chains_l5.yaml). Never printed."""
import math
import os

import numpy as np
import yaml

SITE_YAML = os.environ.get("GNSS_SITE_YAML", "/home/lwlab/gnss/bladerf/broker/chains_l5.yaml")


def _find(d):
    if isinstance(d, dict):
        if "lat" in d and "lon" in d:
            return d
        for v in d.values():
            r = _find(v)
            if r:
                return r
    return None


def rx_ecef():
    """((lat, lon, alt), ECEF position in m, local up unit vector)."""
    p = _find(yaml.safe_load(open(SITE_YAML)))
    if p is None or p.get("lat") is None or p.get("lon") is None:
        raise SystemExit("set lat/lon/alt in %s" % SITE_YAML)
    lat, lon, h = float(p["lat"]), float(p["lon"]), float(p.get("alt") or 0)
    la, lo = math.radians(lat), math.radians(lon)
    a, e2 = 6378137.0, 6.69437999014e-3
    n = a / math.sqrt(1 - e2 * math.sin(la) ** 2)
    xyz = np.array([(n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
                    (n * (1 - e2) + h) * math.sin(la)])
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    return (lat, lon, h), xyz, up
