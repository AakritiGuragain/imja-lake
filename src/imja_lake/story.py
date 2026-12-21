"""Traces Imja in every year and prepares everything the web page shows."""

import json

import geopandas as gpd
import numpy as np
from PIL import Image
from rasterio.features import shapes
from rasterio.warp import transform as project
from scipy import ndimage, stats
from shapely.geometry import shape

from .areas import IMJA, LABEL_YEARS, STORY_YEARS, TEST, TRAIN, VALIDATION
from .labels import imja_published_areas
from .model import GREEN, NIR, SWIR, WEIGHTS, evaluate, load, predict, save, train, water_rule
from .satellite import PIXEL, ROOT, composite

WEB = ROOT / "web"
VIEW = np.s_[70:190, 64:224]  # rows and columns of the Imja image shown on the page
SCALE = 6
MAX_SNOW = 0.35  # on the land around the lake
MAX_ICE = 0.1  # floating on the lake
FORECAST_YEAR = 2030


def lake_at_centre(probability: np.ndarray) -> np.ndarray:
    """The connected patch of water nearest the middle of Imja, without neighbouring ponds."""
    (x,), (y,) = project("EPSG:4326", IMJA.crs, [IMJA.lon], [IMJA.lat])
    col, row = ~IMJA.transform @ (x, y)
    regions, count = ndimage.label(probability > 0.5)
    sizes = np.bincount(regions.ravel(), minlength=count + 1)
    rows, cols = np.indices(regions.shape)
    distance = np.hypot(rows - row, cols - col)
    near = [i for i in range(1, count + 1) if sizes[i] >= 50 and distance[regions == i].min() < 15]
    if not near:
        return np.zeros_like(regions, bool)
    return ndimage.binary_fill_holes(regions == max(near, key=lambda i: sizes[i]))


def snow_and_ice(image: np.ndarray, masks: np.ndarray) -> tuple[float, float]:
    """Share of the land within 600 m that is snowy, and share of the old lake that is frozen.

    Neither looks at how large the lake was that year, so a surprising area cannot decide
    whether its own year counts. `masks` holds the traced lake for every year.
    """
    ever_lake, old_lake = masks.any(axis=0), masks.mean(axis=0) > 0.75
    ring = ndimage.binary_dilation(ever_lake, iterations=600 // PIXEL) & ~ever_lake
    index = (image[GREEN] - image[SWIR]) / np.maximum(image[GREEN] + image[SWIR], 0.01)
    snow = (index > 0.4) & (image[NIR] > 0.11)
    return float(snow[ring].mean()), float(snow[old_lake].mean())


def fit_trend(years: list[int], areas: list[float]) -> dict:
    """A gentle curve through the clear years, with a 95% prediction interval for a future year.

    The growth has sped up. In backtests a straight line always guessed later years too small.
    """
    x, y = np.array(years, float), np.array(areas)
    middle = x.mean()

    def terms(when) -> np.ndarray:
        return np.vander(np.atleast_1d(np.asarray(when, float)) - middle, 3)

    design = terms(x)
    weights, *_ = np.linalg.lstsq(design, y, rcond=None)
    freedom = len(x) - design.shape[1]
    variance = ((y - design @ weights) ** 2).sum() / freedom
    future = terms(FORECAST_YEAR)[0]
    leverage = future @ np.linalg.inv(design.T @ design) @ future
    margin = stats.t.ppf(0.975, freedom) * np.sqrt(variance * (1 + leverage))
    line = list(range(int(x[0]), FORECAST_YEAR + 1))
    first, last = x <= x[0] + 10, x >= x[-1] - 10
    return {
        "curve": [
            [year, round(float(v), 4)] for year, v in zip(line, terms(line) @ weights, strict=True)
        ],
        "first_decade_per_year": round(float(stats.linregress(x[first], y[first]).slope), 4),
        "last_decade_per_year": round(float(stats.linregress(x[last], y[last]).slope), 4),
        "forecast_year": FORECAST_YEAR,
        "forecast": [round(float(future @ weights + side * margin), 3) for side in (-1, 0, 1)],
    }


def outline(mask: np.ndarray) -> list[list[list[float]]]:
    """Smoothed lake outline in page pixels."""
    pieces = [shape(s) for s, value in shapes(mask.astype("uint8")) if value == 1]
    smooth = gpd.GeoSeries(pieces).buffer(0.9).buffer(-0.9).simplify(0.45)
    row, col = VIEW[0].start, VIEW[1].start
    return [
        [[round((x - col) * SCALE, 1), round((y - row) * SCALE, 1)] for x, y in p.exterior.coords]
        for p in smooth.explode()
    ]


def photograph(image: np.ndarray) -> Image.Image:
    """Shortwave infrared, near infrared and green: water turns blue, snow turquoise."""
    view = image[(slice(None), *VIEW)]
    colour = np.stack([view[SWIR] / 0.45, view[NIR] / 0.5, view[GREEN] / 0.45], axis=-1)
    pixels = (np.nan_to_num(np.clip(colour, 0, 1) ** 0.7) * 255).astype("uint8")
    height, width = pixels.shape[:2]
    return Image.fromarray(pixels).resize((width * SCALE, height * SCALE), Image.BICUBIC)


def fit() -> None:
    save(train(TRAIN, VALIDATION))


def test() -> None:
    """Scores the saved model and the simple rule on the region neither has seen."""
    if not WEIGHTS.exists():
        raise SystemExit("No trained model found. Run `imja-lake train` first.")
    model = load()
    results = {"test_area": TEST[0].name, "test_years": LABEL_YEARS}
    for name, flat_only in (("photo_only", False), ("with_terrain", True)):
        threshold = max(
            np.arange(0.0, 0.65, 0.05).round(2).tolist(),
            key=lambda t: evaluate(lambda i: water_rule(i, t), TRAIN + VALIDATION, flat_only)[
                "iou"
            ],
        )
        results[name] = {
            "unet": evaluate(lambda i: predict(model, i) > 0.5, TEST, flat_only),
            "water_rule": evaluate(lambda i, t=threshold: water_rule(i, t), TEST, flat_only),
            "water_rule_threshold": threshold,
        }
    (ROOT / "results" / "test_scores.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def trace() -> None:
    if not WEIGHTS.exists():
        raise SystemExit("No trained model found. Run `imja-lake train` first.")
    model = load()
    images = {year: composite(IMJA, year) for year in STORY_YEARS}
    images = {year: found for year, found in images.items() if found[1]}
    masks = {year: lake_at_centre(predict(model, image)) for year, (image, _) in images.items()}
    every_mask = np.stack(list(masks.values()))

    (WEB / "images").mkdir(parents=True, exist_ok=True)
    records = []
    for year, (image, scenes) in images.items():
        snow, ice = snow_and_ice(image, every_mask)
        photograph(image).save(WEB / "images" / f"{year}.jpg", quality=82, optimize=True)
        records.append(
            {
                "year": year,
                "area_km2": round(float(masks[year].sum()) * PIXEL**2 / 1e6, 4),
                "snow": round(snow, 3),
                "ice": round(ice, 3),
                "clear": snow < MAX_SNOW and ice < MAX_ICE,
                "scenes": scenes,
                "outline": outline(masks[year]),
            }
        )
    clear = [r for r in records if r["clear"]]
    story = {
        "size": [(s.stop - s.start) * SCALE for s in reversed(VIEW)],
        "years": records,
        "published": imja_published_areas(),
        "trend": fit_trend([r["year"] for r in clear], [r["area_km2"] for r in clear]),
        "scores": json.loads((ROOT / "results" / "test_scores.json").read_text()),
    }
    (WEB / "story.json").write_text(json.dumps(story, separators=(",", ":")) + "\n")
    for r in records:
        print(r["year"], r["area_km2"], "clear" if r["clear"] else "hidden", r["snow"], r["ice"])
    print({key: value for key, value in story["trend"].items() if key != "curve"})
