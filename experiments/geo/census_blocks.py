"""Read 2020 Census tabulation blocks (housing units, population, interior point) for one county from the TIGER/Line
attribute table (tl_2020_<state>_tabblock20.dbf), with a minimal dBase reader (no extra packages).

Source: US Census Bureau, 2020 TIGER/Line Shapefiles, TABBLOCK20 (www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/).
Fields used: GEOID20, COUNTYFP20, ALAND20, AWATER20, INTPTLAT20, INTPTLON20, UR20, HOUSING20, POP20.
Check: python -I census_blocks.py <dbf> [county_fips]  -> prints the number of blocks and the totals.
"""
import struct
import sys
from pathlib import Path

import numpy as np


def read_dbf(path, keep=None, row_filter=None):
    """Yield dicts of the requested fields (all if keep is None) for each non-deleted record."""
    with open(path, "rb") as f:
        head = f.read(32)
        n_rec, head_len, rec_len = struct.unpack("<IHH", head[4:12])
        fields, pos = [], 1  # byte 0 of each record = deletion flag
        while True:
            d = f.read(32)
            if d[:1] == b"\r":
                break
            name = d[:11].split(b"\x00")[0].decode("ascii")
            length = d[16]
            fields.append((name, pos, length, chr(d[11])))
            pos += length
        f.seek(head_len)
        want = [x for x in fields if keep is None or x[0] in keep]
        for _ in range(n_rec):
            rec = f.read(rec_len)
            if len(rec) < rec_len:
                break
            if rec[:1] == b"*":
                continue
            row = {name: rec[p:p + ln].decode("utf-8", "replace").strip() for name, p, ln, _ in want}
            if row_filter is None or row_filter(row):
                yield row


def load_blocks(dbf, county="073"):
    """-> dict of numpy arrays for the county's blocks: lat, lon, hu, pop, aland_m2, urban (bool), geoid (list)."""
    keep = {"GEOID20", "COUNTYFP20", "ALAND20", "AWATER20", "INTPTLAT20", "INTPTLON20", "UR20", "HOUSING20", "POP20"}
    rows = list(read_dbf(dbf, keep, lambda r: r["COUNTYFP20"] == county))
    return dict(geoid=[r["GEOID20"] for r in rows],
                lat=np.array([float(r["INTPTLAT20"]) for r in rows]),
                lon=np.array([float(r["INTPTLON20"]) for r in rows]),
                hu=np.array([float(r["HOUSING20"] or 0) for r in rows]),
                pop=np.array([float(r["POP20"] or 0) for r in rows]),
                aland_m2=np.array([float(r["ALAND20"] or 0) for r in rows]),
                urban=np.array([r["UR20"] == "U" for r in rows]))


if __name__ == "__main__":
    b = load_blocks(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "073")
    print(f"blocks {len(b['geoid'])}; housing units {b['hu'].sum():,.0f}; population {b['pop'].sum():,.0f}; "
          f"land {b['aland_m2'].sum() / 1e6:,.0f} km2; urban blocks {b['urban'].mean():.0%}; "
          f"lat {b['lat'].min():.3f}..{b['lat'].max():.3f}, lon {b['lon'].min():.3f}..{b['lon'].max():.3f}")
