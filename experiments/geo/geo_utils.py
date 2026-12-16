"""Small geodesy helpers for camera bearings and triangulation (distances < ~100 km, so a local tangent plane is enough).

Conventions: bearings/azimuths in degrees clockwise from true north, in [0, 360).
Local plane: east/north in metres around a reference point (equirectangular; error < 0.1 % within 100 km).
"""
import math

R_EARTH = 6371008.8


def wrap360(a: float) -> float:
    return a % 360.0


def angdiff(a: float, b: float) -> float:
    """Signed smallest difference a - b in (-180, 180]."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def to_local(lat0, lon0, lat, lon):
    """(east, north) in metres of (lat, lon) relative to (lat0, lon0)."""
    e = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    n = math.radians(lat - lat0) * R_EARTH
    return e, n


def from_local(lat0, lon0, e, n):
    lat = lat0 + math.degrees(n / R_EARTH)
    lon = lon0 + math.degrees(e / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(h))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing from point 1 to point 2."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return wrap360(math.degrees(math.atan2(x, y)))


def pixel_offset_deg(u: float, hfov: float, model: str = "rectilinear") -> float:
    """Horizontal angle of a pixel column relative to the optical axis.
    u = x_norm - 0.5 in [-0.5, 0.5]; hfov = full horizontal field of view in degrees.
    rectilinear (pinhole, undistorted image): atan(2u tan(hfov/2)); equidistant (fisheye-like): u * hfov."""
    if model == "rectilinear":
        return math.degrees(math.atan(2.0 * u * math.tan(math.radians(hfov) / 2.0)))
    if model == "equidistant":
        return u * hfov
    raise ValueError(model)


def ray_dir(bearing: float):
    b = math.radians(bearing)
    return math.sin(b), math.cos(b)  # (east, north)


def intersect_two(p1, b1, p2, b2):
    """Intersect ray p1 + t1*d(b1) with ray p2 + t2*d(b2) in the local plane.
    Returns (point, t1, t2) or None if (near-)parallel. t1, t2 are distances along each ray (negative = behind)."""
    d1, d2 = ray_dir(b1), ray_dir(b2)
    den = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
    if abs(den) < 1e-9:
        return None
    rx, ry = p2[0] - p1[0], p2[1] - p1[1]
    t1 = (rx * (-d2[1]) - ry * (-d2[0])) / den
    t2 = (d1[0] * ry - d1[1] * rx) / den
    return (p1[0] + t1 * d1[0], p1[1] + t1 * d1[1]), t1, t2


def intersect_many(points, bearings):
    """Least-squares point closest (perpendicular distance) to n >= 2 rays. Returns (point, rms_perp_dist_m)."""
    a11 = a12 = a22 = b1 = b2 = 0.0
    for (px, py), br in zip(points, bearings):
        dx, dy = ray_dir(br)
        m11, m12, m22 = 1 - dx * dx, -dx * dy, 1 - dy * dy  # I - d d^T
        a11 += m11; a12 += m12; a22 += m22
        b1 += m11 * px + m12 * py
        b2 += m12 * px + m22 * py
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-9:
        return None, None
    x = (a22 * b1 - a12 * b2) / det
    y = (a11 * b2 - a12 * b1) / det
    ss = 0.0
    for (px, py), br in zip(points, bearings):
        dx, dy = ray_dir(br)
        vx, vy = x - px, y - py
        ss += (vx * dy - vy * dx) ** 2
    return (x, y), math.sqrt(ss / len(points))
