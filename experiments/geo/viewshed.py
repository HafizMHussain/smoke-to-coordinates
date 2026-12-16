"""Line-of-sight (viewshed) toolkit for camera coverage on a terrain model.

Method (radial line-of-sight, as in standard GIS viewshed tools):
- From an observer at elevation z_obs (ground + mast height), cast rays every `daz` degrees and sample the terrain every
  `ds` metres up to `r_max` (bilinear interpolation of the DEM).
- Each terrain sample is lowered by the Earth-curvature drop with atmospheric refraction, d^2 / (2 R) * (1 - k), k = 0.13.
- For each ray the running maximum of the elevation-angle tangent (z - drop - z_obs) / d is the horizon.
- A target at distance d and height h above the ground is visible if its tangent is >= the horizon of all samples closer than
  d - `block_gap` (the gap keeps the target's own slope from hiding it). Targets use the ray nearest to their azimuth.
Distances and bearings use a local equirectangular plane around the observer (error < 0.1 % within 100 km).
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.ndimage import map_coordinates, median_filter

from terrain import load_dem

R_EARTH = 6371008.8
K_REFR = 0.13


def drop_m(d):
    return d * d / (2.0 * R_EARTH) * (1.0 - K_REFR)


def despike(e, size=9, min_dev=60.0, k=8.0, iters=2):
    """Replace artefacts of the terrain tiles by the local median. The tiles carry +-1-7 km spikes and 100-400 m streaks
    along tile seams over flat ground (San Diego Bay, Port of Los Angeles, Mexicali). A cell is an artefact when it departs
    from its size x size median by more than max(min_dev, k x local median absolute deviation), so steep real terrain
    (large deviation) is kept; checked: no change within 300 m of the HPWREN summits. Returns (clean, n_fixed)."""
    x = e.astype(np.float32).copy()
    fixed = np.zeros(x.shape, bool)
    for _ in range(iters):
        med = median_filter(x, size=size)
        dev = np.abs(x - med)
        bad = dev > np.maximum(min_dev, k * median_filter(dev, size=size))
        fixed |= bad
        x = np.where(bad, med, x)
    return x, int(fixed.sum())


class DEM:
    """Regular lat/lon DEM (despiked; sea clamped to 0 m for line of sight; the despiked values with their sign are
    kept as `raw` for the land mask)."""

    def __init__(self, tiles_dir, zoom, bbox):
        e, lon, lat = load_dem(tiles_dir, zoom, bbox)
        e, self.n_despiked = despike(e)
        self.raw = e
        self.z = np.maximum(e, 0.0).astype(np.float32)
        self.lon, self.lat = lon, lat
        self.lon0, self.dlon = float(lon[0]), float(lon[1] - lon[0])
        self.lat0, self.dlat = float(lat[0]), float(lat[0] - lat[1])
        self.bbox = (float(lon[0]), float(lat[-1]), float(lon[-1]), float(lat[0]))

    def rc(self, lat, lon):
        return (self.lat0 - np.asarray(lat, float)) / self.dlat, (np.asarray(lon, float) - self.lon0) / self.dlon

    def sample(self, lat, lon, cval=0.0):
        r, c = self.rc(lat, lon)
        shp = np.shape(r)
        return map_coordinates(self.z, [np.ravel(r), np.ravel(c)], order=1, mode="constant", cval=cval).reshape(shp)

    def local_max(self, lat, lon, half_cells=1):
        """Highest DEM cell within +-half_cells of the point (coordinates of summit stations are often a cell off)."""
        r, c = self.rc(lat, lon)
        r, c = int(round(float(r))), int(round(float(c)))
        if not (0 <= r < self.z.shape[0] and 0 <= c < self.z.shape[1]):
            return float("nan")
        return float(self.z[max(r - half_cells, 0): r + half_cells + 1, max(c - half_cells, 0): c + half_cells + 1].max())

    def inside(self, lat, lon):
        b = self.bbox
        return (b[0] <= lon <= b[2]) and (b[1] <= lat <= b[3])


def local_xy(lat0, lon0, lat, lon):
    e = np.radians(np.asarray(lon, float) - lon0) * R_EARTH * math.cos(math.radians(lat0))
    n = np.radians(np.asarray(lat, float) - lat0) * R_EARTH
    return e, n


class Observer:
    def __init__(self, dem, lat, lon, z_obs, r_max=60000.0, daz=0.1, ds=50.0):
        self.lat, self.lon, self.z_obs = float(lat), float(lon), float(z_obs)
        self.daz, self.ds = daz, ds
        self.n_az = int(round(360.0 / daz))
        d = ds * np.arange(1, int(r_max / ds) + 1)
        a = np.radians(np.arange(self.n_az) * daz)
        e = np.sin(a)[:, None] * d[None, :]
        n = np.cos(a)[:, None] * d[None, :]
        lat_s = self.lat + np.degrees(n / R_EARTH)
        lon_s = self.lon + np.degrees(e / (R_EARTH * math.cos(math.radians(self.lat))))
        z = dem.sample(lat_s, lon_s)
        tan = ((z - drop_m(d)[None, :] - self.z_obs) / d[None, :]).astype(np.float32)
        self.horizon = np.maximum.accumulate(tan, axis=1)  # running max: horizon up to and including each sample
        self.n_d = d.size

    def see(self, lat_t, lon_t, z_t, heights, block_gap=100.0):
        """-> dist_m, bearing_deg, visible[len(heights), n] for targets at heights above their ground z_t."""
        e, n = local_xy(self.lat, self.lon, lat_t, lon_t)
        dist = np.hypot(e, n)
        az = np.degrees(np.arctan2(e, n)) % 360.0
        i = np.rint(az / self.daz).astype(np.int64) % self.n_az
        k = np.floor((dist - block_gap) / self.ds).astype(np.int64) - 1
        hor = self.horizon[i, np.clip(k, 0, self.n_d - 1)].astype(np.float64)
        hor[k < 0] = -np.inf
        dd = np.maximum(dist, 1.0)
        vis = np.stack([(np.asarray(z_t) + h - drop_m(dd) - self.z_obs) / dd >= hor for h in heights])
        return dist, az, vis


def in_fov(az, fov):
    """fov = list of (centre_azimuth, full_width_deg); width >= 360 means all round."""
    ok = np.zeros(np.shape(az), bool)
    for c, w in fov:
        if w >= 360:
            return np.ones(np.shape(az), bool)
        ok |= np.abs((np.asarray(az) - c + 180.0) % 360.0 - 180.0) <= w / 2.0
    return ok


def county_polygons(kml_path, geoid):
    """Outer rings of a county from a Census cartographic-boundary KML -> list of (N, 2) lon/lat arrays."""
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    rings = []
    for pm in ET.parse(kml_path).getroot().iterfind(".//k:Placemark", ns):
        gid = pm.find(".//k:SimpleData[@name='GEOID']", ns)
        if gid is None or gid.text != geoid:
            continue
        for c in pm.iterfind(".//k:outerBoundaryIs/k:LinearRing/k:coordinates", ns):
            rings.append(np.array([[float(v) for v in p.split(",")[:2]] for p in c.text.split()]))
    if not rings:
        raise SystemExit(f"county {geoid} not found in {kml_path}")
    return rings


def inside_rings(rings, lon, lat):
    pts = np.column_stack([np.ravel(lon), np.ravel(lat)])
    ok = np.zeros(len(pts), bool)
    for r in rings:
        ok |= MplPath(r).contains_points(pts)
    return ok.reshape(np.shape(lon))
