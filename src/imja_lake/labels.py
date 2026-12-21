"""Published lake outlines: Hi-MAG for training and testing, GLO as a second opinion on Imja."""

import urllib.request
import zipfile
from functools import cache
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from shapely.geometry import Point

from .areas import IMJA
from .satellite import CACHE, Area

HIMAG_URL = "https://zenodo.org/api/records/4275164/files/Hi-MAG%20database.zip/content"
GLO_URL = "https://zenodo.org/api/records/19370146/files/S2_20172024_NTB_GLOID_v1.02.gpkg/content"


def download(url: str, name: str) -> Path:
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path


@cache
def himag(year: int) -> gpd.GeoDataFrame:
    archive = download(HIMAG_URL, "himag.zip")
    folder = CACHE / "himag"
    if not folder.exists():
        with zipfile.ZipFile(archive) as files:
            files.extractall(folder)
    return gpd.read_file(folder / "Hi-MAG database" / f"Hi_MAG_database_{year}.shp")


def lake_mask(area: Area, year: int) -> np.ndarray:
    lakes = himag(year).to_crs(area.crs).geometry
    left, top = area.transform * (0, 0)
    right, bottom = area.transform * (area.size, area.size)
    lakes = lakes.cx[left:right, bottom:top]
    shape = (area.size, area.size)
    if lakes.empty:
        return np.zeros(shape, np.uint8)
    return rasterize(lakes, out_shape=shape, transform=area.transform, dtype="uint8")


def imja_published_areas() -> dict[str, dict[int, float]]:
    """Area of Imja in square kilometres by year, from two independent teams."""
    here = gpd.GeoSeries([Point(IMJA.lon, IMJA.lat)], crs="EPSG:4326")

    def area_of(lakes: gpd.GeoDataFrame) -> float | None:
        touching = lakes[lakes.distance(here.to_crs(lakes.crs).iloc[0]) < 100]
        return float(touching.area.max() / 1e6) if len(touching) else None

    glo = gpd.read_file(download(GLO_URL, "glo.gpkg"))
    published = {
        "Hi-MAG": {year: area_of(himag(year)) for year in range(2008, 2018)},
        "GLO": {int(year): area_of(lakes) for year, lakes in glo.groupby("AREA_YEAR")},
    }
    return {
        name: {year: round(value, 4) for year, value in series.items() if value}
        for name, series in published.items()
    }
