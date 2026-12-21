"""Where the model learns, where it is checked, and the lake the story is about."""

from .satellite import Area

IMJA = Area("imja", 86.925, 27.898, 256)

TRAIN = [
    Area("kangchenjunga", 87.75, 27.75, 640),
    Area("makalu_east", 87.45, 28.05, 640),
    Area("tingri", 87.45, 28.65, 640),
    Area("shishapangma", 85.72, 28.33, 640),
    Area("gaurishankar", 86.25, 28.35, 640),
    Area("mustang", 83.55, 29.25, 640),
    Area("dolpo", 82.95, 30.45, 640),
    Area("humla", 81.45, 30.42, 640),
]
VALIDATION = [Area("mugu", 82.35, 29.85, 640), Area("rolwaling", 86.45, 27.87, 640)]
# The model never sees this region while training. It contains Imja.
TEST = [Area("everest", 86.93, 27.93, 640)]

LABEL_YEARS = [2009, 2016]  # one Landsat 5 year and one Landsat 8 year
STORY_YEARS = list(range(1987, 2027))
