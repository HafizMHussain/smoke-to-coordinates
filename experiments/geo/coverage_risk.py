"""Risk-weighted camera placement in San Diego County (extends coverage.py: same N1 towers, candidate sites, range R and
plume height h, read from its outputs). Hold-out design: everything used to choose sites comes from 2016-2018; the
chosen sites are scored on the 2019-2021 ignitions.

1. Ignition likelihood on the 500 m land grid, fitted on 2016-2018 WFIGS wildfire ignitions. Models:
     uniform; KDE = Gaussian kernel density of past ignitions;
     HGB = gradient-boosted Poisson regression (scikit-learn HistGradientBoostingRegressor) on static covariates
           (housing units within 1 and 5 km, distance to the nearest block with housing, elevation, slope, northness);
     HGB+KDE = the same with the log KDE of the OTHER training years as an extra covariate.
   Each surface is mixed with a uniform floor eps (p = (1 - eps) p_model + eps / n_cells). Bandwidth, eps and the model
   are chosen by leave-one-year-out (LOYO) within 2016-2018 on the log score per ignition relative to uniform
   (mean of log(n_cells * p) at the held-out ignitions' cells). The chosen model is refitted on 2016-2018 and tested on
   2019-2021: log score, cell-level AUC (cells with >= 1 ignition), share of ignitions in the top 10% / 20% of cells.
2. Housing exposure: 2020 Census housing units (TIGER/Line blocks, interior points) within r km of a cell centre or an
   ignition (r = 2 km; 1 and 5 km as sensitivity), from a 100 m raster convolved with a disc.
3. Placement: k towers added to N1 by greedy maximal covering (objective 'locatable' = >= 2 towers crossing at 10-170
   deg, or 'seen'), with demand weights from (a) land area, (b) 2016-18 ignition points, (c) 2016-18 ignition points x
   housing exposure, (d) the likelihood surface, (e) the risk surface = likelihood x housing exposure; random sets;
   oracles fitted on the 2019-21 ignitions. Scored on the 2019-21 ignitions: share seen / locatable, unweighted and
   weighted by each ignition's housing exposure. 95% CIs of differences from (b) by a spatial block bootstrap of the
   test ignitions (10 km blocks, 2,000 resamples).
Checks: N1 coverage must equal coverage_networks.csv and siting on 2016-18 ignition points must reproduce
holdout_curves.csv (otherwise the run stops).

Outputs (--out_dir): likelihood_loyo.csv, likelihood_test.csv, risk_curves.csv, risk_placement.csv, risk_sites.csv,
risk_sensitivity.csv, surfaces.npz, store_cache.npz, risk_params.json, risk_summary.md;
--tab_out: tab_risk.{md,csv} (main table) and tab_ignition_model.{md,csv}.
Run (from experiments/geo): python -I coverage_risk.py --geo_dir . --sources ../../Datasets/geo_sources
       --cov_dir coverage --out_dir coverage_risk --tab_out ../../paper/tables
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage as cov  # noqa: E402
import viewshed as vs  # noqa: E402
from census_blocks import load_blocks  # noqa: E402

TRAIN, TEST = (2016, 2017, 2018), (2019, 2020, 2021)
KM = 111.195
H_GRID = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
EPS_GRID = (0.01, 0.03, 0.1, 0.3)
RADII = (1.0, 2.0, 5.0)
R_MAIN = 2.0
K, K_CURVE, N_RANDOM, N_BOOT, BLOCK_KM = 10, 20, 200, 2000, 10.0
HGB = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=100,
           l2_regularization=1.0, random_state=0)
FEATURES = ["log1p housing within 1 km", "log1p housing within 5 km", "log distance to housing (km)", "elevation (km)",
            "slope (deg)", "northness"]


# ------------------------------------------------------------------------------------------------ helpers
def proj(lat, lon, lat0, lon0):
    return np.column_stack([(np.asarray(lon, float) - lon0) * KM * math.cos(math.radians(lat0)),
                            (np.asarray(lat, float) - lat0) * KM])


def housing_within(bxy, hu, pts_list, radii, step=0.1):
    """Housing units within each radius of each point: 100 m raster of block interior points, disc convolution."""
    pad = max(radii) + 1.0
    lo = np.min(np.vstack([bxy] + pts_list), axis=0) - pad
    hi = np.max(np.vstack([bxy] + pts_list), axis=0) + pad
    nx, ny = int((hi[0] - lo[0]) / step) + 1, int((hi[1] - lo[1]) / step) + 1
    ras = np.zeros((ny, nx))
    np.add.at(ras, (((bxy[:, 1] - lo[1]) / step).astype(int), ((bxy[:, 0] - lo[0]) / step).astype(int)), hu)
    out = {}
    for r in radii:
        n = int(math.ceil(r / step))
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
        disc = ((xx * step) ** 2 + (yy * step) ** 2 <= r * r).astype(float)
        conv = np.maximum(fftconvolve(ras, disc, mode="same"), 0.0)
        out[r] = [np.round(conv[((p[:, 1] - lo[1]) / step).astype(int), ((p[:, 0] - lo[0]) / step).astype(int)], 3)
                  for p in pts_list]
    return out


def kde_p(pts, gxy, h):
    """Gaussian kernel density of pts at the grid cells, normalised to sum 1 over the cells."""
    if len(pts) == 0:
        return np.full(len(gxy), 1.0 / len(gxy))
    dens = np.zeros(len(gxy))
    for i in range(0, len(pts), 64):
        d2 = ((gxy[:, None, :] - pts[None, i:i + 64, :]) ** 2).sum(-1)
        dens += np.exp(-d2 / (2.0 * h * h)).sum(1)
    return dens / dens.sum()


def mix(p, eps):
    return (1.0 - eps) * p + eps / p.size


def log_gain(q, cells):
    return np.log(q.size * q[cells])


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--cov_dir", required=True, help="coverage.py output folder (towers, candidates, parameters)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tab_out", required=True)
    a = ap.parse_args()
    src, cdir, out = Path(a.sources), Path(a.cov_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    par = json.load(open(cdir / "coverage_params.json"))
    R, h_m = float(par["range_km"]), int(par["smoke_h_m"])
    hi = cov.HEIGHTS.index(h_m)

    # ---------------- study area, ignitions, housing (identical grid and ignitions to coverage.py)
    dem = vs.DEM(src / "terrain_tiles", cov.DEM_ZOOM, cov.DEM_BBOX)
    rings = vs.county_polygons(src / "census_counties" / "extracted" / "cb_2023_us_county_500k.kml", cov.SD_GEOID)
    inc = cov.load_incidents(src, rings)
    gla, glo, ginfo = cov.land_grid(dem, rings)
    n, n_inc = gla.size, len(inc)
    assert n == par["n_grid"] and n_inc == par["n_incidents"], (n, n_inc)
    ila = np.array([r["lat"] for r in inc])
    ilo = np.array([r["lon"] for r in inc])
    year = np.array([r["year"] for r in inc])
    lat0, lon0 = float(gla.mean()), float(glo.mean())
    gxy, ixy = proj(gla, glo, lat0, lon0), proj(ila, ilo, lat0, lon0)
    blk = load_blocks(src / "census_blocks" / "extracted" / "tl_2020_06_tabblock20.dbf", "073")
    bxy = proj(blk["lat"], blk["lon"], lat0, lon0)
    hu = blk["hu"]
    expo = housing_within(bxy, hu, [gxy, ixy], RADII)
    E_cell = {r: v[0] for r, v in expo.items()}
    E_inc = {r: v[1] for r, v in expo.items()}
    d_house = cKDTree(bxy[hu > 0]).query(gxy)[0]
    print(f"grid {n} cells, ignitions {n_inc}; blocks {len(hu)} ({hu.sum():,.0f} housing units); "
          f"exposure done ({time.time() - t0:.0f}s)")

    # terrain covariates at ~500 m scale
    step_m = dem.dlat * 111195.0
    size = max(1, int(round(500.0 / step_m)))
    zs = uniform_filter(dem.z.astype(float), size=size)
    gy, gx = np.gradient(zs)
    dz_dn = -gy / step_m
    dz_de = gx / (dem.dlon * 111195.0 * np.cos(np.radians(dem.lat))[:, None])
    grad = np.hypot(dz_dn, dz_de)
    slope = np.degrees(np.arctan(grad))
    north = np.where(grad > 1e-6, -dz_dn / np.maximum(grad, 1e-12), 0.0)
    rr, cc = dem.rc(gla, glo)
    S = np.column_stack([np.log1p(E_cell[1.0]), np.log1p(E_cell[5.0]), np.log(d_house + 0.05),
                         dem.sample(gla, glo) / 1000.0, map_coordinates(slope, [rr, cc], order=1),
                         map_coordinates(north, [rr, cc], order=1)])

    d_cell, cell_of = cKDTree(gxy).query(ixy)  # (distance km, index of the nearest land cell)
    fit, test = np.isin(year, TRAIN), np.isin(year, TEST)
    counts = {int(y): int((year == y).sum()) for y in sorted(set(year.tolist()))}
    print(f"ignitions per year {counts}; max distance ignition -> nearest land cell {d_cell.max():.2f} km")

    # ---------------- 1. ignition likelihood
    def logkde(years, h):
        return np.log(n * kde_p(ixy[np.isin(year, years)], gxy, h) + 0.01)

    def surface(model, years, h):
        if model == "uniform":
            return np.full(n, 1.0 / n)
        if model == "kde":
            return kde_p(ixy[np.isin(year, years)], gxy, h)
        Xs, ys = [], []
        for y in years:
            X = S if model == "hgb" else np.column_stack([S, logkde([o for o in years if o != y], h)])
            Xs.append(X)
            ys.append(np.bincount(cell_of[year == y], minlength=n))
        m = HistGradientBoostingRegressor(**HGB).fit(np.vstack(Xs), np.concatenate(ys))
        Xp = S if model == "hgb" else np.column_stack([S, logkde(list(years), h)])
        lam = np.maximum(m.predict(Xp), 1e-12)
        return lam / lam.sum()

    def loyo(model, h):
        g = {e: [] for e in EPS_GRID}
        for y_out in TRAIN:
            p = surface(model, tuple(y for y in TRAIN if y != y_out), h)
            cells = cell_of[year == y_out]
            for e in EPS_GRID:
                g[e].extend(log_gain(mix(p, e), cells))
        return {e: float(np.mean(v)) for e, v in g.items()}

    loyo_rows = []
    for h in H_GRID:
        for e, v in loyo("kde", h).items():
            loyo_rows.append(dict(model="kde", h_km=h, eps=e, loyo_gain=round(v, 4)))
    best_kde = max((r for r in loyo_rows if r["model"] == "kde"), key=lambda r: r["loyo_gain"])
    h_star = best_kde["h_km"]
    for model in ("uniform", "hgb", "hgb_kde"):
        for e, v in loyo(model, h_star).items():
            loyo_rows.append(dict(model=model, h_km=h_star if model == "hgb_kde" else "", eps=e, loyo_gain=round(v, 4)))
    cov.write_csv(out / "likelihood_loyo.csv", loyo_rows)
    best = {}
    for model in ("uniform", "kde", "hgb", "hgb_kde"):
        best[model] = max((r for r in loyo_rows if r["model"] == model), key=lambda r: r["loyo_gain"])
    chosen = max(best, key=lambda m: best[m]["loyo_gain"])
    print("LOYO (2016-18) best per model: " + "; ".join(f"{m} {best[m]['loyo_gain']:+.3f} (eps {best[m]['eps']}"
          + (f", h {best[m]['h_km']} km" if best[m]['h_km'] != '' else "") + ")" for m in best)
          + f" -> chosen: {chosen} ({time.time() - t0:.0f}s)")

    test_cells = cell_of[test]
    pos = np.bincount(test_cells, minlength=n) > 0
    surf, test_rows = {}, []
    for model in ("uniform", "kde", "hgb", "hgb_kde"):
        q = mix(surface(model, TRAIN, h_star), best[model]["eps"])
        surf[model] = q
        row = dict(model=model, chosen=int(model == chosen), eps=best[model]["eps"],
                   h_km=h_star if model in ("kde", "hgb_kde") else "", loyo_gain=best[model]["loyo_gain"],
                   test_gain=round(float(np.mean(log_gain(q, test_cells))), 4))
        if model == "uniform":
            row.update(auc=0.5, cap10=10.0, cap20=20.0)
        else:
            rank = np.empty(n, int)
            rank[np.argsort(-q, kind="stable")] = np.arange(n)
            row.update(auc=round(float(roc_auc_score(pos, q)), 4),
                       cap10=round(100.0 * float(np.mean(rank[test_cells] < 0.1 * n)), 1),
                       cap20=round(100.0 * float(np.mean(rank[test_cells] < 0.2 * n)), 1))
        for y in TEST:
            cy = cell_of[year == y]
            row[f"gain_{y}"] = round(float(np.mean(log_gain(q, cy))), 4)
            if model == "uniform":
                row[f"cap10_{y}"] = 10.0
            else:
                row[f"cap10_{y}"] = round(100.0 * float(np.mean(rank[cy] < 0.1 * n)), 1)
        test_rows.append(row)
    cov.write_csv(out / "likelihood_test.csv", test_rows)
    for r in test_rows:
        print(f"  test 2019-21 {r['model']:>8}: gain {r['test_gain']:+.3f} nats/ignition, AUC {r['auc']}, "
              f"top-10% cells hold {r['cap10']}% of ignitions, top-20% {r['cap20']}%")
    L = surf[chosen]
    risk = {r: L * E_cell[r] / float((L * E_cell[r]).sum()) for r in RADII}

    # ---------------- 2. line of sight for N1 + candidates (same towers as coverage.py), cached
    n1 = []
    for r in cov.read_csv(cdir / "towers.csv"):
        if r["network"] != "N1":
            continue
        agl, z = float(r["agl"]), float(r["z_obs"])
        fov = [(float(c), float(w)) for c, w in (x.split("/") for x in r["fov"].split(";"))]
        n1.append(dict(key=r["key"], name=r["name"], src=r["src"], lat=float(r["lat"]), lon=float(r["lon"]), fov=fov,
                       agl=agl, elev=z - agl))
    cands = []
    for r in cov.read_csv(cdir / "candidates.csv"):
        agl, z = float(r["key"].split(",")[2].split(":")[0]), float(r["z_obs"])
        cands.append(dict(key=r["key"], name=r["name"], src=r["src"], lat=float(r["lat"]), lon=float(r["lon"]),
                          fov=[(0.0, 360.0)], agl=agl, elev=z - agl))
    targets = {"inc": (ila, ilo, dem.sample(ila, ilo)), "grid": (gla, glo, dem.sample(gla, glo))}
    store = cov.Store(dem, targets, 60000.0)
    keys = [t["key"] for t in n1 + cands]
    cache = out / "store_cache.npz"
    loaded = False
    if cache.exists():
        with np.load(cache) as z:
            arr = {name: z[name] for name in z.files}  # read each array once
        if [str(x) for x in arr["keys"]] == keys and arr["grid_d"].shape[1] == n and arr["inc_d"].shape[1] == n_inc:
            for j, k in enumerate(keys):
                store.res[k] = {t: (arr[f"{t}_d"][j], arr[f"{t}_az"][j], arr[f"{t}_bits"][j]) for t in ("grid", "inc")}
            loaded = True
    if not loaded:
        for t in n1 + cands:
            store.add(t["key"], t)
        np.savez(cache, keys=np.array(keys),
                 **{f"{t}_{f}": np.stack([store.res[k][t][i] for k in keys]) for t in ("grid", "inc")
                    for i, f in enumerate(("d", "az", "bits"))})
    print(f"line of sight: {len(n1)} N1 towers + {len(cands)} candidates ({'cache' if loaded else 'computed'}, "
          f"{time.time() - t0:.0f}s)")

    base_i = cov.state_of(store, n1, "inc", R, hi, n_inc)
    base_g = cov.state_of(store, n1, "grid", R, hi, n)
    ref = next(r for r in cov.read_csv(cdir / "coverage_networks.csv") if r["network"] == "N1")
    mine = dict(inc_seen=cov.pct(base_i.cnt >= 1), inc_locatable=cov.pct(base_i.loc), area_seen=cov.pct(base_g.cnt >= 1),
                area_locatable=cov.pct(base_g.loc))
    for k_, v in mine.items():
        assert abs(v - float(ref[k_])) < 0.051, f"N1 check failed: {k_} {v} vs {ref[k_]}"
    print(f"check OK: N1 coverage reproduces coverage_networks.csv {mine}")

    cand_keys = [c["key"] for c in cands]
    cs = {c["key"]: c for c in cands}
    S_inc = {k: store.seen(k, cs[k]["fov"], "inc", R, hi) for k in cand_keys}
    S_grid = {k: store.seen(k, cs[k]["fov"], "grid", R, hi) for k in cand_keys}

    def greedy(objective, w_inc=None, w_grid=None, k_max=K_CURVE):
        si, sg = base_i.copy(), base_g.copy()
        pos_w = [w[w > 0].min() for w in (w_inc, w_grid) if w is not None and (w > 0).any()]
        delta = min(pos_w) / (n + 1.0)  # tie-break by unweighted land gain, never worth one smallest demand unit
        chosen_k = []
        for _ in range(k_max):
            best_k, bscore = None, -1.0
            for ck in cand_keys:
                if ck in chosen_k:
                    continue
                s_g, az_g = S_grid[ck]
                new_g = (s_g & (sg.cnt == 0)) if objective == "seen" else sg.gain_loc(s_g, az_g)
                score = delta * np.count_nonzero(new_g)
                if w_grid is not None:
                    score += float(w_grid[new_g].sum())
                if w_inc is not None:
                    s_i, az_i = S_inc[ck]
                    new_i = (s_i & (si.cnt == 0)) if objective == "seen" else si.gain_loc(s_i, az_i)
                    score += float(w_inc[new_i].sum())
                if score > bscore:
                    best_k, bscore = ck, score
            chosen_k.append(best_k)
            si.add(*S_inc[best_k])
            sg.add(*S_grid[best_k])
        return chosen_k

    def indicators(site_keys):
        si = base_i.copy()
        for ck in site_keys:
            si.add(*S_inc[ck])
        return si.cnt >= 1, si.loc.copy()

    def metrics(site_keys, E):
        s, l_ = indicators(site_keys)
        m = test
        return dict(test_seen=round(100.0 * float(s[m].mean()), 1), test_locatable=round(100.0 * float(l_[m].mean()), 1),
                    test_seen_expw=round(100.0 * float((E[m] * s[m]).sum() / E[m].sum()), 1),
                    test_locatable_expw=round(100.0 * float((E[m] * l_[m]).sum() / E[m].sum()), 1))

    E2 = E_inc[R_MAIN]
    methods = [("area", "land area (all cells equal)", None, np.ones(n)),
               ("points", "2016-18 ignition points", fit.astype(float), None),
               ("points_exposure", f"2016-18 ignition points x housing within {R_MAIN:g} km", fit * E2, None),
               ("likelihood", f"ignition likelihood surface ({chosen})", None, L),
               ("risk", f"risk surface = likelihood x housing within {R_MAIN:g} km", None, risk[R_MAIN]),
               ("oracle_count", "oracle: 2019-21 ignition points", test.astype(float), None),
               ("oracle_exposure", f"oracle: 2019-21 ignition points x housing within {R_MAIN:g} km", test * E2, None)]
    sites, curves, picked = [], [], {}
    for obj in ("locatable", "seen"):
        for mid, label, w_i, w_g in methods:
            ch = greedy(obj, w_i, w_g)
            picked[(mid, obj)] = ch
            for k in range(0, K_CURVE + 1):
                curves.append(dict(method=mid, objective=obj, k=k, **metrics(ch[:k], E2)))
            for j, ck in enumerate(ch[:K]):
                c = cs[ck]
                sites.append(dict(method=mid, objective=obj, rank=j + 1, key=ck, src=c["src"], name=c["name"],
                                  lat=c["lat"], lon=c["lon"]))
        print(f"greedy ({obj}) done ({time.time() - t0:.0f}s)")
    cov.write_csv(out / "risk_curves.csv", curves)
    cov.write_csv(out / "risk_sites.csv", sites)

    # reproduction check against coverage.py's temporal hold-out (siting on 2016-18 ignition points)
    hold = {(r["objective"], int(r["k"])): r for r in cov.read_csv(cdir / "holdout_curves.csv")}
    for obj, col in (("locatable", "test_locatable"), ("seen", "test_seen")):
        mine_v = next(c[col] for c in curves if c["method"] == "points" and c["objective"] == obj and c["k"] == K)
        ref_v = float(hold[(obj, K)]["chosen_2016_18"])
        assert abs(mine_v - ref_v) < 0.051, f"hold-out check failed ({obj}): {mine_v} vs {ref_v}"
    print("check OK: siting on 2016-18 ignition points reproduces holdout_curves.csv")

    # random sets and spatial block bootstrap of differences (k = K)
    rand = {obj: [metrics([cand_keys[j] for j in rng.choice(len(cand_keys), K, replace=False)], E2)
                  for _ in range(N_RANDOM)] for obj in ("locatable", "seen")}
    tid = np.nonzero(test)[0]
    bid = np.unique(np.floor(ixy[tid] / BLOCK_KM).astype(int), axis=0, return_inverse=True)[1].ravel()
    nb = int(bid.max()) + 1
    draws = rng.integers(0, nb, size=(N_BOOT, nb))
    cnt_b = np.zeros((N_BOOT, nb))
    for b in range(N_BOOT):
        np.add.at(cnt_b[b], draws[b], 1.0)

    def block_sums(x):
        return np.bincount(bid, weights=x, minlength=nb)

    def boot_metric(x, w):
        return cnt_b @ block_sums(w * x) / (cnt_b @ block_sums(w))

    place_rows = []
    for obj in ("locatable", "seen"):
        ind = {mid: indicators(picked[(mid, obj)][:K]) for mid, *_ in methods}
        ref_ind = ind["points"]
        col = 1 if obj == "locatable" else 0
        for mid, label, *_ in methods:
            m = metrics(picked[(mid, obj)][:K], E2)
            row = dict(objective=obj, method=mid, label=label, k=K, **m)
            for wname, w in (("count", np.ones(tid.size)), ("expw", E2[tid])):
                d = boot_metric(ind[mid][col][tid].astype(float), w) - boot_metric(ref_ind[col][tid].astype(float), w)
                lo_, hi_ = np.percentile(100.0 * d, [2.5, 97.5])
                row[f"diff_vs_points_{wname}_lo"], row[f"diff_vs_points_{wname}_hi"] = round(float(lo_), 1), round(float(hi_), 1)
            place_rows.append(row)
        rr_ = rand[obj]
        place_rows.append(dict(objective=obj, method="random_mean", label=f"random sets of {K} candidates "
                               f"(mean of {N_RANDOM})", k=K, **{c: round(float(np.mean([x[c] for x in rr_])), 1)
                                                               for c in rr_[0]}))
        place_rows.append(dict(objective=obj, method="N1", label="N1 only (k = 0)", k=0, **metrics([], E2)))
    cov.write_csv(out / "risk_placement.csv", place_rows)

    # sensitivity to the exposure radius (objective locatable)
    sens = []
    for r_ in RADII:
        Ei = E_inc[r_]
        sens_methods = [("points", picked[("points", "locatable")]),
                        ("likelihood", picked[("likelihood", "locatable")]),
                        ("points_exposure", greedy("locatable", fit * Ei, None, K)),
                        ("risk", greedy("locatable", None, risk[r_], K)),
                        ("oracle_exposure", greedy("locatable", test * Ei, None, K))]
        for mid, ch in sens_methods:
            sens.append(dict(radius_km=r_, method=mid, **metrics(ch[:K], Ei)))
    cov.write_csv(out / "risk_sensitivity.csv", sens)
    print(f"bootstrap + sensitivity done ({time.time() - t0:.0f}s)")

    # ---------------- outputs: surfaces, parameters, summary, tables
    np.savez_compressed(out / "surfaces.npz", lat=ginfo["lat"], lon=ginfo["lon"], mask=ginfo["mask"],
                        likelihood=L, exposure_2km=E_cell[R_MAIN], risk_2km=risk[R_MAIN],
                        **{f"surf_{m}": v for m, v in surf.items()},
                        inc_lat=ila, inc_lon=ilo, inc_year=year, inc_exposure_2km=E2)
    tE = E2[test]
    srt = np.sort(tE)[::-1]
    params = dict(run=f"{datetime.now():%Y-%m-%d %H:%M}", range_km=R, smoke_h_m=h_m, k=K, train_years=TRAIN,
                  test_years=TEST, ignitions_per_year=counts, n_grid=n, n_blocks=len(hu), housing_units=float(hu.sum()),
                  h_grid_km=H_GRID, eps_grid=EPS_GRID, kde_bandwidth_km=h_star, chosen_model=chosen,
                  chosen_eps=best[chosen]["eps"], hgb=HGB, features=FEATURES, radii_km=RADII, main_radius_km=R_MAIN,
                  n_random=N_RANDOM, n_boot=N_BOOT, block_km=BLOCK_KM, n_test_blocks=nb,
                  test_exposure_median=float(np.median(tE)), test_exposure_zero_share=float(np.mean(tE == 0)),
                  test_exposure_top10pct_share=float(srt[: max(1, int(0.1 * srt.size))].sum() / srt.sum()))
    json.dump(params, open(out / "risk_params.json", "w"), indent=1)

    def pr(obj, mid):
        return next(r for r in place_rows if r["objective"] == obj and r["method"] == mid)

    order = ["N1", "area", "points", "points_exposure", "likelihood", "risk", "random_mean", "oracle_count",
             "oracle_exposure"]
    model_label = {"uniform": "uniform", "kde": "kernel density", "hgb": "boosted Poisson, covariates",
                   "hgb_kde": "boosted Poisson, covariates + kernel density"}[chosen]
    names = {"N1": "N1 only", "area": "+10, land area", "points": "+10, 2016–18 ignition points",
             "points_exposure": f"+10, 2016–18 ignition points × housing ({R_MAIN:g} km)",
             "likelihood": f"+10, ignition likelihood surface ({model_label})",
             "risk": f"+10, likelihood × housing ({R_MAIN:g} km)", "random_mean": f"+10, random (mean of {N_RANDOM})",
             "oracle_count": "+10, oracle (2019–21 ignition points)",
             "oracle_exposure": "+10, oracle (2019–21 ignition points × housing)"}
    tab = []
    for mid in order:
        r = pr("locatable", mid)
        row = {"Siting (objective: locatable)": names[mid], "Ignitions seen, %": r["test_seen"],
               "Ignitions locatable, %": r["test_locatable"], "Exposure-weighted seen, %": r["test_seen_expw"],
               "Exposure-weighted locatable, %": r["test_locatable_expw"]}
        if mid not in ("N1", "random_mean", "points"):
            row["Δ locatable vs points [95% CI]"] = (f"{r['test_locatable'] - pr('locatable', 'points')['test_locatable']:+.1f} "
                                                     f"[{r['diff_vs_points_count_lo']:+.1f}, {r['diff_vs_points_count_hi']:+.1f}]")
            row["Δ exposure-weighted locatable vs points [95% CI]"] = (
                f"{r['test_locatable_expw'] - pr('locatable', 'points')['test_locatable_expw']:+.1f} "
                f"[{r['diff_vs_points_expw_lo']:+.1f}, {r['diff_vs_points_expw_hi']:+.1f}]")
        else:
            row["Δ locatable vs points [95% CI]"] = "–"
            row["Δ exposure-weighted locatable vs points [95% CI]"] = "–"
        tab.append(row)
    tout = Path(a.tab_out)
    cov.write_csv(tout / "tab_risk.csv", tab)
    hdr = list(tab[0].keys())
    md = ["**Table 8. [Caption to be written by the authors.]**", "",
          "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] + ["---:"] * (len(hdr) - 1)) + "|"]
    md += ["| " + " | ".join(str(r[c]) for c in hdr) + " |" for r in tab]
    md += ["", f"Facts for the caption: {int(test.sum())} WFIGS wildfire ignitions 2019-2021 in San Diego County; sites "
           f"chosen with 2016-2018 data only (oracles: with 2019-2021, as upper bounds); seen/locatable as in Table 7 "
           f"(R {R:g} km, plume {h_m} m); exposure = 2020 Census housing units within {R_MAIN:g} km of the ignition; "
           f"CIs: spatial block bootstrap ({BLOCK_KM:g} km blocks, {N_BOOT} resamples) of the test ignitions."]
    (tout / "tab_risk.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tm = [{"Model": {"uniform": "uniform", "kde": f"kernel density (h {h_star:g} km)", "hgb": "boosted Poisson, covariates",
                     "hgb_kde": "boosted Poisson, covariates + KDE"}[r["model"]],
           "Chosen (LOYO)": "yes" if r["chosen"] else "", "LOYO log score, nats/ignition": f"{r['loyo_gain']:+.3f}",
           "Test log score, nats/ignition": f"{r['test_gain']:+.3f}", "Test AUC": r["auc"],
           "Test ignitions in top 10% of cells, %": r["cap10"], "Test ignitions in top 20% of cells, %": r["cap20"],
           **{f"Top-10% share {y}, %": r[f"cap10_{y}"] for y in TEST}} for r in test_rows]
    cov.write_csv(tout / "tab_ignition_model.csv", tm)
    hdr = list(tm[0].keys())
    md = ["**Table S7. [Caption to be written by the authors.]**", "",
          "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join(str(r[c]) for c in hdr) + " |" for r in tm]
    md += ["", f"Facts for the caption: 500 m land cells ({n}); fitted on {int(fit.sum())} ignitions 2016-2018, tested on "
           f"{int(test.sum())} ignitions 2019-2021; LOYO = leave-one-year-out within 2016-2018; log score = mean of "
           f"log(n_cells x p) at the ignitions' cells (0 = uniform); covariates: {', '.join(FEATURES)}."]
    (tout / "tab_ignition_model.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    lines = ["# Risk-weighted camera placement: numbers only (generated by coverage_risk.py)", "",
             f"Run {params['run']}; {time.time() - t0:.0f} s. Parameters: `risk_params.json`.", "",
             f"Ignitions per year: {counts}. Training (2016-18): {int(fit.sum())}; test (2019-21): {int(test.sum())}.",
             f"Housing: {len(hu)} blocks, {hu.sum():,.0f} units. Test ignitions: median housing within {R_MAIN:g} km "
             f"{params['test_exposure_median']:,.0f}; share with none {params['test_exposure_zero_share']:.1%}; the top 10% "
             f"of test ignitions carry {params['test_exposure_top10pct_share']:.1%} of the exposure weight.", "",
             "## Ignition likelihood (LOYO within 2016-18; test 2019-21)", "",
             "| model | eps | LOYO gain | test gain | AUC | top10% | top20% | " +
             " | ".join(f"gain {y}" for y in TEST) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(TEST)]
    lines += [f"| {r['model']}{' (chosen)' if r['chosen'] else ''} | {r['eps']} | {r['loyo_gain']:+.3f} | "
              f"{r['test_gain']:+.3f} | {r['auc']} | {r['cap10']} | {r['cap20']} | " +
              " | ".join(f"{r[f'gain_{y}']:+.3f}" for y in TEST) + " |" for r in test_rows]
    lines += ["", f"KDE bandwidth (LOYO): {h_star:g} km.", "",
              "## Placement, k = 10 added to N1, scored on 2019-21 ignitions", ""]
    for obj in ("locatable", "seen"):
        lines += [f"### objective: {obj}", "", "| method | seen % | locatable % | exp-w seen % | exp-w locatable % | "
                  f"diff vs points, {obj} % (count) 95% CI | diff vs points, {obj} % (exp-w) 95% CI |",
                  "|---|---:|---:|---:|---:|---|---|"]
        for mid in order:
            r = pr(obj, mid)
            ci = (f"[{r['diff_vs_points_count_lo']:+.1f}, {r['diff_vs_points_count_hi']:+.1f}] | "
                  f"[{r['diff_vs_points_expw_lo']:+.1f}, {r['diff_vs_points_expw_hi']:+.1f}]") \
                if "diff_vs_points_count_lo" in r else "– | –"
            lines.append(f"| {mid} | {r['test_seen']} | {r['test_locatable']} | {r['test_seen_expw']} | "
                         f"{r['test_locatable_expw']} | {ci} |")
        lines.append("")
    lines += ["## Sensitivity to the exposure radius (objective locatable, k = 10)", "",
              "| radius km | method | locatable % | exp-w locatable % |", "|---:|---|---:|---:|"]
    lines += [f"| {s['radius_km']:g} | {s['method']} | {s['test_locatable']} | {s['test_locatable_expw']} |" for s in sens]
    (out / "risk_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out / "risk_summary.md", f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
