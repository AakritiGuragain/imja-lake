# The Lake That Wasn't There

A 1963 map of the glacier below Island Peak, near Everest, shows five small ponds and no lake. Today Imja lake covers about 250 football pitches. This project traces it in free satellite images from 1989 to 2026 and lets the lake tell the story itself.

**[See the lake grow year by year →](https://aakritiguragain.github.io/imja-lake/)**

| 1992 | 2024 |
|---|---|
| ![Imja lake in 1992](web/images/1992.jpg) | ![Imja lake in 2024](web/images/2024.jpg) |

Colours are shifted to show water: lakes are deep blue, snow is turquoise, rock is brown and pink.

## What I found

- **The lake grew from 0.65 km² in 1992 to 1.77 km² in 2024.**
- **Its growth sped up**, from about 3 football pitches a year in the first decade to about 7 a year in the last.
- **The numbers hold up.** They typically differ by 5% from two maps made by other teams.

## How it works

1. **One image per year.** Each autumn's clearest Landsat scenes are combined with a median, which removes clouds because clouds move and lakes do not.
2. **A small U-Net marks the water.** It has about a million parameters and learned from published lake outlines in eight other parts of the Himalaya.
3. **Unclear years are left out.** If snow covers the land around the lake, or ice covers the lake, the year is marked as not measured. The check never looks at the measured area, so an odd result cannot remove itself.

### Test on unseen ground

Overlap (IoU) with the Hi-MAG outlines for every lake in the Everest region, which was kept out of training:

| Method | Photo alone | With a terrain filter |
|---|---|---|
| U-Net | **64%** | **78%** |
| Colour rule (NDWI) | 16% | 68% |

### The mistake that taught me most

My first model also saw a map of how steep the ground is, and it scored better in the test. But it refused to see any new water at the eastern end of Imja after about 2017. The terrain map was roughly ten years old and still showed a slope of ice there, so the model trusted the map over the photo. The final model sees only the photo. Terrain is used as a filter in the regional test, and never for Imja.

## Run it

View the page:

```bash
python3 -m http.server -d web
```

Rebuild everything. The images and outlines download by themselves, with no account needed, and take about 400 MB on disk:

```bash
uv sync
uv run imja-lake train   # fit the model
uv run imja-lake test    # score it on the Everest region
uv run imja-lake trace   # measure Imja and fill the page
uv run pytest
```

## Limits

- **This is not a flood forecast.** Flood risk depends on the natural dam, the volume of water and what might fall in. This project measures surface area only.
- One pixel is 30 metres wide, so small changes from year to year are noise.
- The 2030 estimate only extends the curve. I chose a curve over a straight line after backtests showed that the line kept guessing later years too small.
- The test region was scored more than once, because I changed the model after finding the terrain problem.

## Sources

- Images: Landsat Collection 2, courtesy of the U.S. Geological Survey, through [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2)
- Terrain: Copernicus DEM GLO-30
- Lake outlines: [Hi-MAG](https://doi.org/10.5281/zenodo.4275164) and [Glacial Lake Observatory](https://zenodo.org/records/19370146), both CC BY 4.0
- History: [NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/imja-tsho-nepal-46405/) and [a 2014 study of the lake](https://tc.copernicus.org/articles/8/1661/2014/tc-8-1661-2014.pdf)

## Licence

[MIT](LICENSE) for the code. The data keeps its own licences.
