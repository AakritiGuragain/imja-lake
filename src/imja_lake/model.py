"""A small U-Net that marks lake pixels, and the simple rule it has to beat."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .areas import LABEL_YEARS
from .labels import lake_mask
from .satellite import ROOT, Area, composite, slope

WEIGHTS = ROOT / "results" / "model.pt"
PATCH = 128
MAX_SLOPE = 15  # degrees
GREEN, RED, NIR, SWIR = 1, 2, 3, 4


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def features(image: np.ndarray) -> np.ndarray:
    """Six reflectance bands plus a water index and a snow index, on similar scales.

    Terrain is left out on purpose. Elevation maps are a snapshot. Where a lake has since eaten into
    its glacier they still show a slope of ice, and a model that sees them misses the new water.
    """

    def index(a: int, b: int) -> np.ndarray:
        return np.clip((image[a] - image[b]) / np.maximum(image[a] + image[b], 0.01), -1, 1)

    bands = np.clip(image, 0, 1) * 2 - 0.5
    stack = [*bands, index(GREEN, NIR), index(GREEN, SWIR)]
    return np.nan_to_num(np.stack(stack)).astype(np.float32)


def water_rule(image: np.ndarray, threshold: float) -> np.ndarray:
    """The classic baseline: water is bright in green and dark in near infrared."""
    ratio = (image[GREEN] - image[NIR]) / np.maximum(image[GREEN] + image[NIR], 0.01)
    return ratio > threshold


class UNet(nn.Module):
    def __init__(self, channels: int = 8, width: int = 24):
        super().__init__()
        w = width
        self.down1, self.down2, self.down3 = (
            block(channels, w),
            block(w, 2 * w),
            block(2 * w, 4 * w),
        )
        self.bottom = block(4 * w, 8 * w)
        self.up3, self.up2, self.up1 = block(12 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w)
        self.head = nn.Conv2d(w, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.down1(x)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.down3(F.max_pool2d(b, 2))
        y = self.bottom(F.max_pool2d(c, 2))
        for up, skip in ((self.up3, c), (self.up2, b), (self.up1, a)):
            y = up(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), skip], 1))
        return self.head(y)


def block(inputs: int, outputs: int) -> nn.Sequential:
    layers = []
    for channels in (inputs, outputs):
        layers += [nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                   nn.BatchNorm2d(outputs), nn.ReLU()]  # fmt: skip
    return nn.Sequential(*layers)


def load_examples(areas: list[Area]) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (features(composite(area, year)[0]), lake_mask(area, year))
        for area in areas
        for year in LABEL_YEARS
    ]


def sample(examples: list, count: int, rng: np.random.Generator) -> tuple:
    """Random flipped and rotated patches, two thirds of them centred near a lake."""
    images, masks = [], []
    for _ in range(count):
        image, mask = examples[rng.integers(len(examples))]
        limit = mask.shape[0] - PATCH
        row, col = rng.integers(limit + 1, size=2)
        lakes = np.argwhere(mask)
        if len(lakes) and rng.random() < 2 / 3:
            centre = lakes[rng.integers(len(lakes))] + rng.integers(-40, 41, size=2)
            row, col = np.clip(centre - PATCH // 2, 0, limit)
        area = np.s_[..., row : row + PATCH, col : col + PATCH]
        turns, flip = rng.integers(4), rng.random() < 0.5
        for source, target in ((image[area], images), (mask[area], masks)):
            patch = np.rot90(source, turns, axes=(-2, -1))
            target.append((patch[..., ::-1] if flip else patch).copy())
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(masks)).float()


def loss_function(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy plus Dice, so that rare lake pixels still count."""
    probability = logits.sigmoid()
    overlap = 2 * (probability * target).sum() + 1
    dice = 1 - overlap / (probability.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + dice


def predict(model: UNet, image: np.ndarray) -> np.ndarray:
    """Lake probability for every pixel."""
    where = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(features(image))[None].to(where)
        return model(x)[0, 0].sigmoid().cpu().numpy()


def scores(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    predicted, actual = predicted.astype(bool), actual.astype(bool)
    hit = (predicted & actual).sum()
    return {
        "iou": float(hit / max((predicted | actual).sum(), 1)),
        "precision": float(hit / max(predicted.sum(), 1)),
        "recall": float(hit / max(actual.sum(), 1)),
    }


def evaluate(predictor, areas: list[Area], flat_only: bool = False) -> dict[str, float]:
    """Scores over all pixels of all the areas. `flat_only` discards water found on steep ground."""
    predicted, actual = [], []
    for area in areas:
        allowed = slope(area) < MAX_SLOPE if flat_only else True
        for year in LABEL_YEARS:
            predicted.append(predictor(composite(area, year)[0]) & allowed)
            actual.append(lake_mask(area, year))
    return scores(np.stack(predicted), np.stack(actual))


def train(areas: list[Area], validation: list[Area], steps: int = 1500, seed: int = 0) -> UNet:
    """Keeps the weights that do best on the validation areas, never the test area."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    examples = load_examples(areas)
    model = UNet().to(device())
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    best, best_weights = -1.0, None
    for step in range(1, steps + 1):
        model.train()
        images, masks = (t.to(device()) for t in sample(examples, 16, rng))
        loss = loss_function(model(images)[:, 0], masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 100 == 0:
            iou = evaluate(lambda image: predict(model, image) > 0.5, validation)["iou"]
            print(f"step {step}: loss {loss.item():.3f}, validation IoU {iou:.3f}", flush=True)
            if iou > best:
                best = iou
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_weights)
    return model


def save(model: UNet) -> None:
    WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in
                model.cpu().state_dict().items()}, WEIGHTS)  # fmt: skip


def load() -> UNet:
    model = UNet()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True))
    return model
