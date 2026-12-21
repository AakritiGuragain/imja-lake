"""Builds one clean image per year from free Landsat scenes on Microsoft Planetary Computer."""

import json
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as project

API = "https://planetarycomputer.microsoft.com/api"
BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
PIXEL = 30
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
SEASON = ("09-15", "11-30")  # after the monsoon clouds, before the lakes freeze over
MAX_SCENES = 6
GDAL = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_TIMEOUT": "60",
}


@dataclass(frozen=True)
class Area:
    """A square of land, `size` pixels wide, centred on a longitude and latitude."""

    name: str
    lon: float
    lat: float
    size: int

    @property
    def crs(self) -> str:
        return f"EPSG:326{int((self.lon + 180) // 6) + 1}"

    @property
    def transform(self):
        (x,), (y,) = project("EPSG:4326", self.crs, [self.lon], [self.lat])
        half = self.size * PIXEL / 2
        return from_origin(round((x - half) / PIXEL) * PIXEL, round((y + half) / PIXEL) * PIXEL,
                           PIXEL, PIXEL)  # fmt: skip


def request(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body else None
    for attempt in range(5):
        try:
            call = urllib.request.Request(url, data, {"Content-Type": "application/json"})
            with urllib.request.urlopen(call, timeout=60) as response:
                return json.load(response)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def search(collection: str, area: Area, **filters) -> list[dict]:
    point = {"type": "Point", "coordinates": [area.lon, area.lat]}
    body = {"collections": [collection], "intersects": point, "limit": 100, **filters}
    return request(f"{API}/stac/v1/search", body)["features"]


def read(href: str, token: str, area: Area, resampling=Resampling.nearest) -> np.ndarray:
    grid = dict(crs=area.crs, transform=area.transform, width=area.size, height=area.size)
    for attempt in range(4):
        try:
            with (
                rasterio.Env(**GDAL),
                rasterio.open(f"{href}?{token}") as source,
                WarpedVRT(source, resampling=resampling, **grid) as view,
            ):
                return view.read(1)
        except rasterio.errors.RasterioError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def pick_scenes(area: Area, year: int) -> list[dict]:
    """Clearest scenes of the season. Landsat 7 is a last resort: it has stripes after 2003."""
    scenes = search(
        "landsat-c2-l2",
        area,
        datetime=f"{year}-{SEASON[0]}T00:00:00Z/{year}-{SEASON[1]}T23:59:59Z",
        query={"eo:cloud_cover": {"lt": 40}, "landsat:collection_category": {"eq": "T1"}},
    )
    preferred = [s for s in scenes if s["properties"]["platform"] != "landsat-7"]
    scenes = preferred if len(preferred) >= 2 else scenes
    return sorted(scenes, key=lambda s: s["properties"]["eo:cloud_cover"])[:MAX_SCENES]


def load_scene(scene: dict, token: str, area: Area) -> np.ndarray | None:
    """Reflectance for one scene, or None if the archive's copy cannot be read."""
    try:
        with ThreadPoolExecutor(3) as pool:
            hrefs = [scene["assets"][band]["href"] for band in BANDS]
            raw = np.stack(list(pool.map(lambda href: read(href, token, area), hrefs)))
    except rasterio.errors.RasterioError:
        print(f"skipping {scene['id']}: the archive copy cannot be read")
        return None
    image = raw.astype(np.float32) * 0.0000275 - 0.2  # Landsat's published scaling
    image[raw == 0] = np.nan  # no data, such as the Landsat 7 stripes
    return image


def composite(area: Area, year: int) -> tuple[np.ndarray, list[str]]:
    """Median reflectance (bands, rows, columns) and the ids of the scenes behind it.

    The median removes clouds, which move between dates. Landsat's own cloud flags are not used:
    here they mark permanent snow as cloud and deep valleys as cloud shadow.
    """
    path = CACHE / f"{area.name}_{year}.npz"
    if path.exists():
        saved = np.load(path)
        return saved["image"].astype(np.float32), saved["scenes"].tolist()

    scenes = pick_scenes(area, year)
    if not scenes:
        return np.full((len(BANDS), area.size, area.size), np.nan, np.float32), []
    token = request(f"{API}/sas/v1/token/landsat-c2-l2")["token"]
    with ThreadPoolExecutor(MAX_SCENES) as pool:
        loaded = list(pool.map(lambda scene: load_scene(scene, token, area), scenes))
    kept = [(s["id"], image) for s, image in zip(scenes, loaded, strict=True) if image is not None]
    ids, stack = [i for i, _ in kept], [image for _, image in kept]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # pixels with no data in any scene
        image = np.nanmedian(np.stack(stack), axis=0)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, image=image.astype(np.float16), scenes=ids)
    return image, ids


def slope(area: Area) -> np.ndarray:
    """Steepness in degrees. Lakes are flat, while the mountain shadows that mimic them are not."""
    path = CACHE / f"{area.name}_slope.npy"
    if path.exists():
        return np.load(path)
    corners = [area.transform * (i, j) for i in (0, area.size) for j in (0, area.size)]
    lons, lats = project(area.crs, "EPSG:4326", *zip(*corners, strict=True))
    box = [min(lons), min(lats), max(lons), max(lats)]
    body = {"collections": ["cop-dem-glo-30"], "bbox": box, "limit": 10}
    tiles = request(f"{API}/stac/v1/search", body)["features"]
    token = request(f"{API}/sas/v1/token/cop-dem-glo-30")["token"]
    height = np.max(
        [read(t["assets"]["data"]["href"], token, area, Resampling.bilinear) for t in tiles], axis=0
    )
    rise = np.gradient(height, PIXEL)
    degrees = np.degrees(np.arctan(np.hypot(*rise))).astype(np.float32)
    CACHE.mkdir(exist_ok=True)
    np.save(path, degrees)
    return degrees
