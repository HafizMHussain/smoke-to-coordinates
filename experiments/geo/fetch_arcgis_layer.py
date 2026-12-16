"""Download one public ArcGIS FeatureServer layer as GeoJSON (WGS84), with paging, plus a FETCH_INFO.json record.

Layers used for Step 5:
  Cal OES California Webcams (ALERTCalifornia + ALERTWildfire incl. Nevada; View_Degrees = live PTZ azimuth)
    https://services.arcgis.com/BLN4oKB0N1YSgvY8/arcgis/rest/services/CalOES_California_Webcams/FeatureServer/0
    (catalogue page: https://data.amerigeoss.org/dataset/camera-locations)
  AlertWest Oregon cameras (catalogue page: https://catalog.data.gov/dataset/alertwest-oregon-cameras)
    https://services.arcgis.com/uUvqNMGPm7axC2dD/arcgis/rest/services/AlertWest_Oregon/FeatureServer/0
  WFIGS Incident Locations (NIFC, IRWIN-based; FireDiscoveryDateTime, InitialLatitude/Longitude, IncidentSize, ...)
    https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Incident_Locations/FeatureServer/0
  US Census Bureau TIGERweb, 2020 Census Blocks (HU100 = housing units, POP100, INTPTLAT/INTPTLON = interior point;
    attributes only, --no_geometry): https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/2

Camera layers are LIVE (PTZ azimuths change all the time), so the fetch time is recorded.
Usage:  python -I fetch_arcgis_layer.py <layer_url> <out.geojson> [--where SQL] [--bbox xmin,ymin,xmax,ymax]
                                        [--out_fields a,b,c] [--no_geometry]
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PAGE = 1000


def fetch_layer(layer_url: str, where: str = "1=1", bbox=None, out_fields: str = "*", geometry: bool = True,
                page: int = PAGE) -> dict:
    features, offset = [], 0
    while True:
        params = {"where": where, "outFields": out_fields, "outSR": 4326, "f": "geojson",
                  "resultOffset": offset, "resultRecordCount": page}
        if not geometry:  # attributes only; stable paging order
            params.update(returnGeometry="false", orderByFields="OBJECTID")
        if bbox:
            params.update(geometry=json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                               "spatialReference": {"wkid": 4326}}),
                          geometryType="esriGeometryEnvelope", inSR=4326, spatialRel="esriSpatialRelIntersects")
        data = urllib.parse.urlencode(params).encode()  # POST: long where/geometry strings
        for attempt in range(4):  # the Census server sometimes resets the connection: retry
            try:
                with urllib.request.urlopen(f"{layer_url}/query", data=data, timeout=180) as r:
                    resp = json.load(r)
                break
            except (ConnectionError, OSError) as e:
                if attempt == 3:
                    raise
                print(f"  retry after {type(e).__name__}")
                time.sleep(5 * (attempt + 1))
        if "error" in resp:
            raise RuntimeError(resp["error"])
        feats = resp.get("features", [])
        features.extend(feats)
        print(f"offset {offset} -> {len(feats)} features")
        if len(feats) < page and not resp.get("exceededTransferLimit") and not resp.get("properties", {}).get("exceededTransferLimit"):
            break
        if not feats:
            break
        offset += len(feats)
        time.sleep(1)
    return {"type": "FeatureCollection", "features": features}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer_url")
    ap.add_argument("out")
    ap.add_argument("--where", default="1=1")
    ap.add_argument("--bbox", help="xmin,ymin,xmax,ymax in WGS84")
    ap.add_argument("--out_fields", default="*", help="comma-separated attribute names (default all)")
    ap.add_argument("--no_geometry", action="store_true", help="attributes only (returnGeometry=false)")
    ap.add_argument("--page", type=int, default=PAGE, help="records per request")
    a = ap.parse_args()
    layer_url, out = a.layer_url.rstrip("/"), Path(a.out)
    bbox = [float(v) for v in a.bbox.split(",")] if a.bbox else None
    out.parent.mkdir(parents=True, exist_ok=True)
    fc = fetch_layer(layer_url, a.where, bbox, a.out_fields, not a.no_geometry, a.page)
    out.write_text(json.dumps(fc), encoding="utf-8")
    info_path = out.parent / "FETCH_INFO.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info[out.name] = {"layer_url": layer_url, "where": a.where, "bbox": bbox, "out_fields": a.out_fields,
                      "geometry": not a.no_geometry, "features": len(fc["features"]),
                      "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info[out.name])


if __name__ == "__main__":
    main()
