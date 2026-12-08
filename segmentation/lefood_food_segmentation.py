"""Deterministic CPU food-foreground artifacts for the LeFood mass pilot.

This module intentionally lives outside the live VLM runner.  It turns the
already-frozen, truth-free 20-pair inference manifest into a second frozen
manifest whose food masks are predictions from a pinned FoodSeg103 semantic
segmentation model.  The masks are automatic research inputs, never labels.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


SCHEMA_VERSION = "lefood-segmented-pilot20-inputs-1.0"
LAYOUT_VERSION = "lefood-food-foreground-muted-context-1024x512-v1"
METHOD_ID = "foodseg103_mobilenetv2_color_texture_refined_union_v1"
METHOD_VERSION = "1.0"
MODEL_REPO_ID = "mawiie/food-segmentation-mobilenet"
MODEL_REVISION = "93d8c84b121ecce76ed752be538e01d72df15825"
MODEL_FILENAME = "best_model.pth"
MODEL_SHA256 = "6ecc4da2210d8a2128f6a79670d40f25c8f5ffbf11b3358689669c431896600f"
MODEL_SIZE_BYTES = 17_908_102
MODEL_REPORTED_MIOU_PERCENT = 23.33
MODEL_LICENSE = "MIT"
MODEL_ARCHITECTURE = "DeepLabV3+ with MobileNetV2 encoder"
MODEL_TRAINING_DATASET = "FoodSeg103"

PANE_WIDTH = 512
PANE_HEIGHT = 512
CANVAS_WIDTH = 1024
CANVAS_HEIGHT = 512
BACKGROUND_RGB = (242, 242, 242)
NON_FOOD_ORIGINAL_ALPHA = 0.22
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VISUAL_CONDITIONS = ("post_only", "pre_post")
PLATE_SUPPORT_X_RADIUS = 246.0
PLATE_SUPPORT_Y_RADIUS = 196.0
TEXTURE_SUPPORT_X_RADIUS = 196.0
TEXTURE_SUPPORT_Y_RADIUS = 152.0
COLOR_CHROMA_THRESHOLD = 16.0
COLOR_SATURATION_THRESHOLD = 0.065
EXTREME_DARK_LUMA_THRESHOLD = 92.0
TEXTURE_RESIDUAL_THRESHOLD = 7.0
TEXTURE_GRADIENT_THRESHOLD = 14.0
TEXTURE_MAX_LUMA = 247.0
SEED_DILATION_SIZE = 25


class FoodSegmentationError(ValueError):
    """The frozen segmentation artifacts could not be prepared safely."""


class PaneSegmenter(Protocol):
    """Minimal interface used by artifact generation and test doubles."""

    def predict_mask(self, pane: Image.Image) -> Image.Image:
        """Return a 512x512 ``L`` mask whose nonzero pixels are food."""


@dataclass(frozen=True, slots=True)
class LeFoodSegmentationArtifacts:
    output_root: Path
    segmented_manifest_path: Path
    segmented_manifest_sha256: str
    source_pane_contact_sheet_path: Path
    condition_contact_sheet_path: Path
    sample_count: int
    unique_pane_count: int


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _relative_posix(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, start=base)).as_posix()


def _resolve_declared_path(manifest_parent: Path, declared: object) -> Path:
    if not isinstance(declared, str) or not declared:
        raise FoodSegmentationError("manifest artifact path must be a non-empty string")
    candidate = Path(declared)
    if candidate.is_absolute():
        return candidate.resolve()
    return (manifest_parent / candidate).resolve()


def _load_source_manifest(path: Path, expected_sha256: str) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"source inference manifest does not exist: {path}")
    actual_sha256 = _file_sha256(path)
    if actual_sha256 != expected_sha256.lower():
        raise FoodSegmentationError(
            "source inference manifest hash mismatch: "
            f"expected {expected_sha256.lower()}, observed {actual_sha256}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FoodSegmentationError("source inference manifest is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise FoodSegmentationError("source inference manifest root must be an object")
    if payload.get("image_size") != {"width": CANVAS_WIDTH, "height": CANVAS_HEIGHT}:
        raise FoodSegmentationError("source images must be 1024x512 composites")
    if tuple(payload.get("visual_conditions", ())) != VISUAL_CONDITIONS:
        raise FoodSegmentationError("source visual-condition order drifted")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 20:
        raise FoodSegmentationError("source manifest must contain the frozen 20 samples")
    return payload


def _validate_weights(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"pinned segmentation weights do not exist: {path}")
    if path.stat().st_size != MODEL_SIZE_BYTES:
        raise FoodSegmentationError(
            f"segmentation weight size mismatch: expected {MODEL_SIZE_BYTES}, "
            f"observed {path.stat().st_size}"
        )
    actual = _file_sha256(path)
    if actual != MODEL_SHA256:
        raise FoodSegmentationError(
            f"segmentation weight hash mismatch: expected {MODEL_SHA256}, observed {actual}"
        )


class FoodSeg103MobileNetSegmenter:
    """Pinned DeepLabV3+/MobileNetV2 inference on CPU only.

    The checkpoint is loaded with ``weights_only=True`` and then checked
    strictly against a freshly constructed 104-class architecture.  No pickle
    globals from the downloaded file are executed.
    """

    def __init__(self, weights_path: Path | str, *, threads: int = 4) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        _validate_weights(self.weights_path)
        try:
            import torch
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise FoodSegmentationError(
                "CPU segmentation dependencies are missing; install the pinned "
                "requirements-segmentation-cpu.txt environment"
            ) from exc

        torch.set_num_threads(max(1, int(threads)))
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        model = smp.DeepLabV3Plus(
            encoder_name="mobilenet_v2",
            encoder_weights=None,
            in_channels=3,
            classes=104,
        )
        state = torch.load(
            self.weights_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(state, Mapping) or not state:
            raise FoodSegmentationError("checkpoint is not a non-empty state dictionary")
        if any(not isinstance(key, str) for key in state):
            raise FoodSegmentationError("checkpoint state dictionary contains a non-string key")
        if any(not isinstance(value, torch.Tensor) for value in state.values()):
            raise FoodSegmentationError("checkpoint state dictionary contains a non-tensor value")
        model.load_state_dict(state, strict=True)
        model.eval()
        self._model = model
        self._torch = torch
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def predict_mask(self, pane: Image.Image) -> Image.Image:
        if pane.size != (PANE_WIDTH, PANE_HEIGHT):
            raise FoodSegmentationError(
                f"segmenter requires a 512x512 pane, observed {pane.size}"
            )
        rgb = np.asarray(pane.convert("RGB"), dtype=np.float32) / np.float32(255.0)
        tensor = self._torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
        tensor = (tensor - self._mean) / self._std
        with self._torch.inference_mode():
            logits = self._model(tensor)
            classes = logits.argmax(dim=1)[0]
        # FoodSeg103 convention: class zero is background.  The ablation uses a
        # binary union of every one of the 103 food-category predictions.
        mask = (classes != 0).to(dtype=self._torch.uint8).mul(255).cpu().numpy()
        union = Image.fromarray(mask, mode="L")
        return _refine_model_union_mask(pane, union)


def _refine_model_union_mask(pane: Image.Image, union_mask: Image.Image) -> Image.Image:
    """Suppress smooth plate hallucinations while retaining food proposals.

    FoodSeg103 provides the semantic proposal.  A pixel can survive only near a
    deterministic appearance seed: chromatic food, extremely dark food, or
    compact high-frequency texture in the center of the plate.  Dilating those
    seeds within the original proposal recovers smooth interiors without
    inventing regions that the neural model did not predict.
    """

    if pane.size != (PANE_WIDTH, PANE_HEIGHT) or union_mask.size != pane.size:
        raise FoodSegmentationError("refinement requires matching 512x512 inputs")
    rgb = np.asarray(pane.convert("RGB"), dtype=np.float32)
    union = np.asarray(union_mask.convert("L"), dtype=np.uint8) > 0
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    chroma = maximum - minimum
    saturation = chroma / np.maximum(maximum, np.float32(1.0))
    luma = (
        rgb[:, :, 0] * np.float32(0.299)
        + rgb[:, :, 1] * np.float32(0.587)
        + rgb[:, :, 2] * np.float32(0.114)
    )
    blurred = np.asarray(
        Image.fromarray(np.rint(luma).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=2.0)
        ),
        dtype=np.float32,
    )
    residual = np.abs(luma - blurred)
    gradient_x = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gradient_y = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    gradient = np.maximum(gradient_x, gradient_y)

    yy, xx = np.ogrid[:PANE_HEIGHT, :PANE_WIDTH]
    plate_support = (
        ((xx - PANE_WIDTH / 2.0) / PLATE_SUPPORT_X_RADIUS) ** 2
        + ((yy - PANE_HEIGHT / 2.0) / PLATE_SUPPORT_Y_RADIUS) ** 2
        <= 1.0
    )
    texture_support = (
        ((xx - PANE_WIDTH / 2.0) / TEXTURE_SUPPORT_X_RADIUS) ** 2
        + ((yy - PANE_HEIGHT / 2.0) / TEXTURE_SUPPORT_Y_RADIUS) ** 2
        <= 1.0
    )
    chromatic_seed = (
        (chroma >= COLOR_CHROMA_THRESHOLD)
        & (saturation >= COLOR_SATURATION_THRESHOLD)
    )
    dark_seed = luma <= EXTREME_DARK_LUMA_THRESHOLD
    texture_seed = (
        texture_support
        & (luma <= TEXTURE_MAX_LUMA)
        & (
            (residual >= TEXTURE_RESIDUAL_THRESHOLD)
            | (gradient >= TEXTURE_GRADIENT_THRESHOLD)
        )
    )
    seeds = union & plate_support & (chromatic_seed | dark_seed | texture_seed)
    dilated = np.asarray(
        Image.fromarray(seeds.astype(np.uint8) * 255, mode="L").filter(
            ImageFilter.MaxFilter(size=SEED_DILATION_SIZE)
        ),
        dtype=np.uint8,
    ) > 0
    refined = union & plate_support & dilated
    return Image.fromarray(refined.astype(np.uint8) * 255, mode="L")


def _save_clean_png(image: Image.Image, path: Path, *, expected_mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False, compress_level=9)
    with Image.open(path) as opened:
        opened.verify()
    with Image.open(path) as opened:
        if opened.size != (CANVAS_WIDTH, CANVAS_HEIGHT):
            raise FoodSegmentationError(f"rendered artifact has wrong size: {path}")
        if opened.mode != expected_mode:
            raise FoodSegmentationError(
                f"rendered artifact mode is {opened.mode}, expected {expected_mode}: {path}"
            )
        if opened.info:
            raise FoodSegmentationError(f"rendered PNG contains metadata: {path}")


def _mute_non_food(pane: Image.Image, mask: Image.Image) -> Image.Image:
    rgb = np.asarray(pane.convert("RGB"), dtype=np.uint8)
    keep = np.asarray(mask.convert("L"), dtype=np.uint8) > 0
    muted = np.rint(
        rgb.astype(np.float32) * np.float32(NON_FOOD_ORIGINAL_ALPHA)
        + np.asarray(BACKGROUND_RGB, dtype=np.float32)
        * np.float32(1.0 - NON_FOOD_ORIGINAL_ALPHA)
    ).clip(0, 255).astype(np.uint8)
    output = np.where(keep[:, :, None], rgb, muted)
    return Image.fromarray(output, mode="RGB")


def _split_canvas(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    if image.size != (CANVAS_WIDTH, CANVAS_HEIGHT):
        raise FoodSegmentationError(
            f"source composite must be 1024x512, observed {image.size}"
        )
    return (
        image.crop((0, 0, PANE_WIDTH, PANE_HEIGHT)).convert("RGB"),
        image.crop((PANE_WIDTH, 0, CANVAS_WIDTH, CANVAS_HEIGHT)).convert("RGB"),
    )


def _pane_sha256(pane: Image.Image) -> str:
    digest = hashlib.sha256()
    digest.update(pane.mode.encode("ascii"))
    digest.update(str(pane.size).encode("ascii"))
    digest.update(pane.tobytes())
    return digest.hexdigest()


def _mask_fraction(mask: Image.Image) -> float:
    values = np.asarray(mask.convert("L"), dtype=np.uint8)
    return float(np.count_nonzero(values) / values.size)


def _render_condition(
    source_image: Image.Image,
    *,
    segmenter: PaneSegmenter,
    pane_cache: dict[str, tuple[Image.Image, Image.Image, float]],
) -> tuple[Image.Image, Image.Image, dict[str, float]]:
    segmented_panes: list[Image.Image] = []
    masks: list[Image.Image] = []
    fractions: list[float] = []
    for pane in _split_canvas(source_image):
        pane_hash = _pane_sha256(pane)
        cached = pane_cache.get(pane_hash)
        if cached is None:
            mask = segmenter.predict_mask(pane)
            if mask.size != (PANE_WIDTH, PANE_HEIGHT) or mask.mode != "L":
                raise FoodSegmentationError("segmenter returned a non-512x512 L mask")
            values = np.asarray(mask, dtype=np.uint8)
            if not np.isin(values, np.asarray((0, 255), dtype=np.uint8)).all():
                raise FoodSegmentationError("segmenter returned a non-binary mask")
            fraction = _mask_fraction(mask)
            segmented = _mute_non_food(pane, mask)
            cached = (segmented, mask, fraction)
            pane_cache[pane_hash] = cached
        segmented, mask, fraction = cached
        segmented_panes.append(segmented.copy())
        masks.append(mask.copy())
        fractions.append(fraction)

    composite = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), BACKGROUND_RGB)
    composite.paste(segmented_panes[0], (0, 0))
    composite.paste(segmented_panes[1], (PANE_WIDTH, 0))
    mask_composite = Image.new("L", (CANVAS_WIDTH, CANVAS_HEIGHT), 0)
    mask_composite.paste(masks[0], (0, 0))
    mask_composite.paste(masks[1], (PANE_WIDTH, 0))
    return composite, mask_composite, {
        "panel_a": fractions[0],
        "panel_b": fractions[1],
    }


def _open_verified_source(path: Path, expected_sha256: str) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"source condition image does not exist: {path}")
    actual = _file_sha256(path)
    if actual != expected_sha256:
        raise FoodSegmentationError(
            f"source image hash mismatch for {path}: expected {expected_sha256}, observed {actual}"
        )
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise FoodSegmentationError(f"cannot read source condition image: {path}") from exc
    if image.size != (CANVAS_WIDTH, CANVAS_HEIGHT):
        raise FoodSegmentationError(f"source condition image has wrong size: {path}")
    return image


def _make_source_pane_contact_sheet(
    rows: Sequence[dict[str, object]],
    *,
    source_root: Path,
    output_root: Path,
    output_path: Path,
) -> None:
    """Show raw, binary mask, and rendered output for all 40 unique panes."""

    margin = 14
    header = 62
    row_height = 210
    thumb_size = (240, 180)
    sheet = Image.new("RGB", (1540, header + row_height * len(rows)), (238, 241, 245))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.rectangle((0, 0, sheet.width, header), fill=(24, 38, 61))
    draw.text((margin, 10), "LeFood automatic refined FoodSeg103 mask QA - all 40 source panes", font=font, fill="white")
    draw.text(
        (margin, 34),
        "Per sample: Panel A raw / mask / segmented    Panel B raw / mask / segmented",
        font=font,
        fill=(215, 225, 238),
    )

    for row_index, row in enumerate(rows):
        y0 = header + row_index * row_height
        draw.rectangle(
            (0, y0, sheet.width, y0 + row_height),
            fill=(255, 255, 255) if row_index % 2 == 0 else (246, 248, 251),
        )
        draw.text((margin, y0 + 8), str(row["sample_key"]), font=font, fill=(25, 36, 54))
        artifacts = row["condition_artifacts"]
        assert isinstance(artifacts, dict)
        artifact = artifacts["pre_post"]
        assert isinstance(artifact, dict)
        source = _open_verified_source(
            source_root / str(artifact["source_path_internal"]),
            str(artifact["source_sha256"]),
        )
        with Image.open(output_root / str(artifact["path"])) as opened:
            segmented = opened.convert("RGB")
        with Image.open(output_root / str(artifact["mask_path"])) as opened:
            mask = opened.convert("L")
        images: list[Image.Image] = []
        labels: list[str] = []
        for panel_index, panel_name in enumerate(("A / BEFORE", "B / RETURNED")):
            x1 = panel_index * PANE_WIDTH
            x2 = x1 + PANE_WIDTH
            raw_pane = source.crop((x1, 0, x2, PANE_HEIGHT))
            mask_pane = mask.crop((x1, 0, x2, PANE_HEIGHT)).convert("RGB")
            segmented_pane = segmented.crop((x1, 0, x2, PANE_HEIGHT))
            images.extend((raw_pane, mask_pane, segmented_pane))
            labels.extend((f"{panel_name} RAW", f"{panel_name} MASK", f"{panel_name} SEG"))
        for column, (image, label) in enumerate(zip(images, labels, strict=True)):
            thumb = ImageOps.contain(image, thumb_size, method=Image.Resampling.LANCZOS)
            x = margin + column * 254
            y = y0 + 28
            sheet.paste(thumb, (x, y))
            draw.text((x, y0 + 188), label, font=font, fill=(65, 76, 92))
        draw.line((0, y0 + row_height - 1, sheet.width, y0 + row_height - 1), fill=(207, 214, 224))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG", optimize=False, compress_level=9)


def _make_condition_contact_sheet(
    rows: Sequence[dict[str, object]],
    *,
    source_root: Path,
    output_root: Path,
    output_path: Path,
) -> None:
    """Show raw-versus-segmented composites for both frozen view conditions."""

    margin = 14
    header = 62
    row_height = 240
    thumb_size = (360, 180)
    sheet = Image.new("RGB", (1540, header + row_height * len(rows)), (238, 241, 245))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.rectangle((0, 0, sheet.width, header), fill=(24, 38, 61))
    draw.text((margin, 10), "LeFood segmented-condition QA - 20 samples x 2 view setups", font=font, fill="white")
    draw.text(
        (margin, 34),
        "POST ONLY raw / segmented    PRE + POST raw / segmented",
        font=font,
        fill=(215, 225, 238),
    )
    for row_index, row in enumerate(rows):
        y0 = header + row_index * row_height
        draw.rectangle(
            (0, y0, sheet.width, y0 + row_height),
            fill=(255, 255, 255) if row_index % 2 == 0 else (246, 248, 251),
        )
        draw.text((margin, y0 + 8), str(row["sample_key"]), font=font, fill=(25, 36, 54))
        artifacts = row["condition_artifacts"]
        assert isinstance(artifacts, dict)
        images: list[Image.Image] = []
        labels: list[str] = []
        for condition in VISUAL_CONDITIONS:
            artifact = artifacts[condition]
            assert isinstance(artifact, dict)
            raw = _open_verified_source(
                source_root / str(artifact["source_path_internal"]),
                str(artifact["source_sha256"]),
            )
            with Image.open(output_root / str(artifact["path"])) as opened:
                segmented = opened.convert("RGB")
            images.extend((raw, segmented))
            labels.extend((f"{condition.upper()} RAW", f"{condition.upper()} SEGMENTED"))
        for column, (image, label) in enumerate(zip(images, labels, strict=True)):
            thumb = ImageOps.contain(image, thumb_size, method=Image.Resampling.LANCZOS)
            x = margin + column * 380
            y = y0 + 32
            sheet.paste(thumb, (x, y))
            draw.text((x, y0 + 218), label, font=font, fill=(65, 76, 92))
        draw.line((0, y0 + row_height - 1, sheet.width, y0 + row_height - 1), fill=(207, 214, 224))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG", optimize=False, compress_level=9)


def _assert_truth_free(manifest: Mapping[str, object]) -> None:
    serialized = _canonical_json_bytes(manifest).decode("utf-8").casefold()
    forbidden = (
        "food_name",
        "weight_before",
        "weight_after",
        "leftover_fraction",
        "consumed_mass",
        "record_id",
        "group_id",
        "folder_id",
        "mass_stratum",
        "visual_estimate",
        "anomaly_flags",
    )
    if any(token in serialized for token in forbidden):
        raise AssertionError("protected truth leaked into segmented inference manifest")


def prepare_lefood_food_segmentation(
    source_manifest_path: Path | str,
    source_manifest_sha256: str,
    output_root: Path | str,
    weights_path: Path | str,
    *,
    implementation_path: Path | str,
    requirements_path: Path | str,
    segmenter: PaneSegmenter | None = None,
    threads: int = 4,
) -> LeFoodSegmentationArtifacts:
    """Generate a frozen segmented-image factor without opening protected truth."""

    source_manifest = Path(source_manifest_path).expanduser().resolve()
    source_root = source_manifest.parent
    output = Path(output_root).expanduser().resolve()
    weights = Path(weights_path).expanduser().resolve()
    implementation = Path(implementation_path).expanduser().resolve()
    requirements = Path(requirements_path).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen segmentation root: {output}")
    if not implementation.is_file() or not requirements.is_file():
        raise FileNotFoundError("implementation or segmentation requirements file is missing")
    _validate_weights(weights)
    source_sha_before = _file_sha256(source_manifest)
    source = _load_source_manifest(source_manifest, source_manifest_sha256)
    if segmenter is None:
        segmenter = FoodSeg103MobileNetSegmenter(weights, threads=threads)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        snapshot_root = staging / "implementation"
        snapshot_root.mkdir(parents=True, exist_ok=True)
        implementation_snapshot = snapshot_root / implementation.name
        requirements_snapshot = snapshot_root / requirements.name
        shutil.copyfile(implementation, implementation_snapshot)
        shutil.copyfile(requirements, requirements_snapshot)

        pane_cache: dict[str, tuple[Image.Image, Image.Image, float]] = {}
        sample_rows_internal: list[dict[str, object]] = []
        source_samples = source["samples"]
        assert isinstance(source_samples, list)
        for source_sample in source_samples:
            if not isinstance(source_sample, dict):
                raise FoodSegmentationError("source sample must be an object")
            sample_key = source_sample.get("sample_key")
            source_artifacts = source_sample.get("condition_artifacts")
            if not isinstance(sample_key, str) or not isinstance(source_artifacts, dict):
                raise FoodSegmentationError("source sample fields are invalid")
            artifacts: dict[str, dict[str, object]] = {}
            for condition in VISUAL_CONDITIONS:
                raw_artifact = source_artifacts.get(condition)
                if not isinstance(raw_artifact, dict):
                    raise FoodSegmentationError(f"missing source condition {condition}")
                raw_path = _resolve_declared_path(source_root, raw_artifact.get("path"))
                raw_sha = raw_artifact.get("sha256")
                if not isinstance(raw_sha, str) or len(raw_sha) != 64:
                    raise FoodSegmentationError("source image hash is invalid")
                raw_image = _open_verified_source(raw_path, raw_sha)
                segmented, mask, fractions = _render_condition(
                    raw_image,
                    segmenter=segmenter,
                    pane_cache=pane_cache,
                )
                relative_image = Path("images") / f"{sample_key}__{condition}__segmented.png"
                relative_mask = Path("masks") / f"{sample_key}__{condition}__mask.png"
                _save_clean_png(segmented, staging / relative_image, expected_mode="RGB")
                _save_clean_png(mask, staging / relative_mask, expected_mode="L")
                artifacts[condition] = {
                    "condition": condition,
                    "segmentation": "segmented",
                    "path": relative_image.as_posix(),
                    "sha256": _file_sha256(staging / relative_image),
                    "source_path": _relative_posix(raw_path, output),
                    "source_path_internal": _relative_posix(raw_path, source_root),
                    "source_sha256": raw_sha,
                    "mask_path": relative_mask.as_posix(),
                    "mask_sha256": _file_sha256(staging / relative_mask),
                    "width": CANVAS_WIDTH,
                    "height": CANVAS_HEIGHT,
                    "foreground_pixel_fraction": float(
                        (fractions["panel_a"] + fractions["panel_b"]) / 2.0
                    ),
                    "panel_foreground_pixel_fractions": fractions,
                }
            sample_rows_internal.append(
                {"sample_key": sample_key, "condition_artifacts": artifacts}
            )

        if len(pane_cache) != 40:
            raise FoodSegmentationError(
                f"expected 40 unique source panes, observed {len(pane_cache)}"
            )

        parameters = {
            "input_pane_size": {"width": PANE_WIDTH, "height": PANE_HEIGHT},
            "normalization": {
                "scale": "uint8_rgb_divide_by_255_float32",
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
            },
            "decision_rule": "argmax class index; food foreground is union of classes 1 through 103",
            "mask_postprocessing": {
                "operation": "intersect neural union with dilated deterministic appearance seeds",
                "plate_support_radii_px": [
                    PLATE_SUPPORT_X_RADIUS,
                    PLATE_SUPPORT_Y_RADIUS,
                ],
                "texture_support_radii_px": [
                    TEXTURE_SUPPORT_X_RADIUS,
                    TEXTURE_SUPPORT_Y_RADIUS,
                ],
                "color_chroma_threshold": COLOR_CHROMA_THRESHOLD,
                "color_saturation_threshold": COLOR_SATURATION_THRESHOLD,
                "extreme_dark_luma_threshold": EXTREME_DARK_LUMA_THRESHOLD,
                "texture_residual_threshold": TEXTURE_RESIDUAL_THRESHOLD,
                "texture_gradient_threshold": TEXTURE_GRADIENT_THRESHOLD,
                "texture_max_luma": TEXTURE_MAX_LUMA,
                "seed_dilation_size": SEED_DILATION_SIZE,
            },
            "non_food_rendering": {
                "operation": "linear blend toward neutral background",
                "original_pixel_alpha": NON_FOOD_ORIGINAL_ALPHA,
                "neutral_rgb": list(BACKGROUND_RGB),
            },
            "inference_device": "cpu",
            "deterministic_algorithms": True,
            "threads": max(1, int(threads)),
        }
        manifest_rows: list[dict[str, object]] = []
        for row in sample_rows_internal:
            artifacts = row["condition_artifacts"]
            assert isinstance(artifacts, dict)
            clean_artifacts = {}
            for condition, artifact in artifacts.items():
                assert isinstance(artifact, dict)
                clean_artifacts[condition] = {
                    key: value
                    for key, value in artifact.items()
                    if key != "source_path_internal"
                }
            manifest_rows.append(
                {"sample_key": row["sample_key"], "condition_artifacts": clean_artifacts}
            )

        manifest: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "source_inference_manifest": {
                "path": _relative_posix(source_manifest, output),
                "sha256": source_manifest_sha256.lower(),
                "schema_version": source.get("schema_version"),
            },
            "layout_version": LAYOUT_VERSION,
            "visual_conditions": list(VISUAL_CONDITIONS),
            "image_size": {"width": CANVAS_WIDTH, "height": CANVAS_HEIGHT},
            "segmentation": {
                "method_id": METHOD_ID,
                "method_version": METHOD_VERSION,
                "mode": "automatic_cpu_no_training",
                "target": "food_foreground",
                "automatic_not_ground_truth": True,
                "implementation": {
                    "path": _relative_posix(implementation_snapshot, staging),
                    "sha256": _file_sha256(implementation_snapshot),
                    "requirements_path": _relative_posix(requirements_snapshot, staging),
                    "requirements_sha256": _file_sha256(requirements_snapshot),
                },
                "model": {
                    "repo_id": MODEL_REPO_ID,
                    "revision": MODEL_REVISION,
                    "filename": MODEL_FILENAME,
                    "path": _relative_posix(weights, output),
                    "sha256": MODEL_SHA256,
                    "size_bytes": MODEL_SIZE_BYTES,
                    "architecture": MODEL_ARCHITECTURE,
                    "training_dataset": MODEL_TRAINING_DATASET,
                    "classes": 104,
                    "background_class_index": 0,
                    "reported_validation_miou_percent": MODEL_REPORTED_MIOU_PERCENT,
                    "license": MODEL_LICENSE,
                },
                "parameters": parameters,
                "parameters_sha256": _canonical_digest(parameters),
                "background_rgb": list(BACKGROUND_RGB),
                "limitations": [
                    "Masks are automatic model predictions, not ground-truth annotations.",
                    "The model card reports 23.33% multiclass validation mIoU on FoodSeg103.",
                    "FoodSeg103 differs from LeFood leftovers; domain shift and missed crumbs are possible.",
                    "All non-background categories are collapsed into one neural proposal mask.",
                    "A deterministic color-and-texture refinement suppresses broad smooth-plate false positives.",
                    "The refinement is specific to LeFood's centered-plate acquisition geometry.",
                    "Muted non-food pixels preserve weak checkerboard scale context instead of deleting it.",
                    "This pilot tests one frozen segmenter and does not compare segmentation architectures.",
                ],
            },
            "samples": manifest_rows,
        }
        _assert_truth_free(manifest)
        manifest_path = staging / "segmented_inference_manifest.json"
        _write_json(manifest_path, manifest)
        manifest_sha = _file_sha256(manifest_path)

        source_pane_sheet = staging / "qa" / "source_pane_contact_sheet.png"
        condition_sheet = staging / "qa" / "condition_contact_sheet.png"
        _make_source_pane_contact_sheet(
            sample_rows_internal,
            source_root=source_root,
            output_root=staging,
            output_path=source_pane_sheet,
        )
        _make_condition_contact_sheet(
            sample_rows_internal,
            source_root=source_root,
            output_root=staging,
            output_path=condition_sheet,
        )

        if _file_sha256(source_manifest) != source_sha_before:
            raise FoodSegmentationError("source inference manifest changed during generation")
        if len(list((staging / "images").glob("*.png"))) != 40:
            raise FoodSegmentationError("segmented condition grid is incomplete")
        if len(list((staging / "masks").glob("*.png"))) != 40:
            raise FoodSegmentationError("segmentation mask grid is incomplete")

        staging.replace(output)
        return LeFoodSegmentationArtifacts(
            output_root=output,
            segmented_manifest_path=output / "segmented_inference_manifest.json",
            segmented_manifest_sha256=manifest_sha,
            source_pane_contact_sheet_path=output / "qa" / "source_pane_contact_sheet.png",
            condition_contact_sheet_path=output / "qa" / "condition_contact_sheet.png",
            sample_count=20,
            unique_pane_count=len(pane_cache),
        )
    except Exception:
        if staging.is_dir():
            shutil.rmtree(staging)
        raise


__all__ = [
    "FoodSeg103MobileNetSegmenter",
    "FoodSegmentationError",
    "LeFoodSegmentationArtifacts",
    "METHOD_ID",
    "MODEL_REVISION",
    "MODEL_SHA256",
    "prepare_lefood_food_segmentation",
]
