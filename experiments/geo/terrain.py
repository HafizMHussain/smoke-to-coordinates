"""Terrain (DEM) from the public AWS Terrain Tiles ("terrarium" PNG encoding), for basemaps and later DEM ranging.

Source: AWS Open Data "Terrain Tiles" (https://registry.opendata.aws/terrain-tiles/), tiles at
  https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png
  elevation_m = R*256 + G + B/256 - 32768. Attribution (required): Mapzen terrain tiles; data from USGS 3DEP/NED, SRTM,
  GMTED2010, ETOPO1 and others (see the registry page).
Tiles are cached under <tiles_dir>/{z}/{x}/{y}.png (data only).

CLI:  python -I terrain.py <tiles_dir> <zoom> <xmin,ymin,xmax,ymax>      (downloads the missing tiles)
"""
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def tile_to_lat(y, z):
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** z))))


def tile_range(bbox, z):
    x0, y0 = lonlat_to_tile(bbox[0], bbox[3], z)
    x1, y1 = lonlat_to_tile(bbox[2], bbox[1], z)
    return range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)


def fetch(tiles_dir, z, bbox):
    xs, ys = tile_range(bbox, z)
    n_new = 0
    for x in xs:
        for y in ys:
            p = Path(tiles_dir) / str(z) / str(x) / f"{y}.png"
            if p.exists():
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(URL.format(z=z, x=x, y=y), timeout=60) as r:
                p.write_bytes(r.read())
            n_new += 1
            time.sleep(0.05)
    print(f"zoom {z}: {len(xs) * len(ys)} tiles, {n_new} downloaded")


def load_dem(tiles_dir, z, bbox, n_lat=None):
    """Mosaic tiles covering bbox and resample rows to a regular latitude grid.
    -> (elev[nlat, nlon] float32, lon[nlon], lat[nlat] descending)."""
    xs, ys = tile_range(bbox, z)
    rows = []
    for y in ys:
        row = []
        for x in xs:
            a = np.asarray(Image.open(Path(tiles_dir) / str(z) / str(x) / f"{y}.png").convert("RGB"), dtype=np.float32)
            row.append(a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768)
        rows.append(np.concatenate(row, axis=1))
    m = np.concatenate(rows, axis=0)
    px_x = xs.start + (np.arange(m.shape[1]) + 0.5) / 256
    px_y = ys.start + (np.arange(m.shape[0]) + 0.5) / 256
    lon = px_x / 2 ** z * 360 - 180
    lat_rows = np.array([tile_to_lat(v, z) for v in px_y])  # descending
    keep_x = (lon >= bbox[0]) & (lon <= bbox[2])
    lon, m = lon[keep_x], m[:, keep_x]
    n_lat = n_lat or int(m.shape[0])
    lat = np.linspace(min(bbox[3], lat_rows[0]), max(bbox[1], lat_rows[-1]), n_lat)
    out = np.empty((n_lat, m.shape[1]), dtype=np.float32)
    for j in range(m.shape[1]):  # rows are Mercator-spaced: interpolate each column to regular latitude
        out[:, j] = np.interp(-lat, -lat_rows, m[:, j])
    return out, lon, lat


def hillshade(elev, lon, lat, azimuth=315.0, altitude=45.0, z_factor=1.0):
    dy = abs(lat[1] - lat[0]) * 111320.0
    dx = abs(lon[1] - lon[0]) * 111320.0 * math.cos(math.radians(float(np.mean(lat))))
    gy, gx = np.gradient(elev * z_factor, dy, dx)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)  # rows go north -> south
    az, alt = math.radians(azimuth), math.radians(altitude)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


if __name__ == "__main__":
    fetch(sys.argv[1], int(sys.argv[2]), [float(v) for v in sys.argv[3].split(",")])
