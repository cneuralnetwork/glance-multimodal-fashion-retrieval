"""Dataset curation utilities; downloads are explicit and assets never enter Git."""

from __future__ import annotations

import csv
import io
import json
import random
import textwrap
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image, ImageDraw

from .colors import infer_palette_color
from .io import write_jsonl
from .schemas import BoundingBox, Garment, ImageRecord
from .taxonomy import COLORS, RETRIEVABLE_CATEGORIES, canonical_category, canonical_color

# Open Images image-level labels are deliberately used only to *propose* and rank candidates.
# A scene is not accepted as ground truth until the subsequent VLM/human audit.  The values are
# ranked from scene-specific evidence to useful but ambiguous supporting evidence.
CONTEXT_HINTS: dict[str, dict[str, int]] = {
    "office": {
        "Office": 10,
        "Office building": 9,
        "Office chair": 8,
        "Desk": 7,
        "Computer desk": 7,
        "Computer monitor": 6,
        "Businessperson": 6,
        "Formal wear": 4,
        "Suit": 3,
        "Computer": 2,
        "Table": 1,
        "Chair": 1,
    },
    "urban_street": {
        "Street": 10,
        "Sidewalk": 10,
        "Road": 8,
        "Street light": 6,
        "Street sign": 6,
        "Downtown": 6,
        "Urban area": 5,
        "City": 4,
        "Cityscape": 4,
        "Building": 1,
    },
    "park": {
        "Park": 10,
        "National park": 10,
        "State park": 10,
        "Garden": 7,
        "Outdoor bench": 7,
        "Bench": 6,
        "Grass": 3,
        "Tree": 1,
    },
    "home": {
        "Home": 10,
        "Living room": 10,
        "Kitchen": 9,
        "Apartment": 8,
        "House": 6,
        "Bedroom": 6,
        "Couch": 4,
        "Bed": 4,
        "Coffee table": 3,
        "Furniture": 2,
        "Table": 1,
        "Chair": 1,
    },
}


def _find_attr_color(attributes: list[str]) -> str | None:
    for attribute in attributes:
        words = attribute.lower().replace("-", " ").split()
        for word in words:
            color = canonical_color(word)
            if color in COLORS:
                return color
    return None


def _normalized_box(box: list[float], width: float, height: float) -> BoundingBox | None:
    if len(box) != 4 or width <= 0 or height <= 0:
        return None
    x, y, w, h = (float(value) for value in box)
    x, y = max(0.0, x / width), max(0.0, y / height)
    w, h = min(1 - x, w / width), min(1 - y, h / height)
    if w <= 0 or h <= 0:
        return None
    return BoundingBox(x=x, y=y, width=w, height=h)


def build_fashionpedia_records(
    annotations_path: Path,
    images_dir: Path,
    *,
    limit: int = 700,
    seed: int = 7,
    infer_colors: bool = True,
) -> list[ImageRecord]:
    """Build a deterministic, category-balanced Fashionpedia subset from native annotations.

    Full apparel/accessory instances are retained; Fashionpedia parts (for example sleeves and
    pockets) are intentionally excluded from the retrieval object list. Native attributes do not
    carry broad color labels consistently, so colors are inferred from the supplied instance box.
    """

    payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    category_names = {item["id"]: item["name"] for item in payload["categories"]}
    attribute_names = {item["id"]: item["name"] for item in payload.get("attributes", [])}
    image_by_id = {item["id"]: item for item in payload["images"]}
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in payload["annotations"]:
        if annotation["image_id"] in image_by_id:
            by_image[annotation["image_id"]].append(annotation)

    candidates: dict[str, list[ImageRecord]] = defaultdict(list)
    for image_id, image_annotations in by_image.items():
        image = image_by_id[image_id]
        image_path = images_dir / image["file_name"]
        if not image_path.exists():
            continue
        garments: list[Garment] = []
        for index, annotation in enumerate(image_annotations):
            raw_attributes = [attribute_names[attr] for attr in annotation.get("attribute_ids", []) if attr in attribute_names]
            category = canonical_category(category_names.get(annotation["category_id"], "unknown"))
            if category not in RETRIEVABLE_CATEGORIES:
                continue
            bbox = _normalized_box(annotation.get("bbox", []), image["width"], image["height"])
            color = _find_attr_color(raw_attributes)
            if color is None and infer_colors and bbox is not None:
                try:
                    color = infer_palette_color(image_path, bbox=bbox)
                except (OSError, ValueError):
                    # A malformed or exceptionally tiny source box must not stop corpus curation.
                    color = None
            garments.append(
                Garment(
                    id=f"fashionpedia-{image_id}-{index}",
                    category=category,
                    color=color,
                    attributes=[attribute.lower() for attribute in raw_attributes],
                    bbox=bbox,
                    confidence="native",
                )
            )
        if not garments:
            continue
        categories = {garment.category for garment in garments}
        styles: list[str] = []
        if categories.intersection({"coat", "jacket"}):
            styles.append("outerwear")
        if "tie" in categories:
            styles.append("formal")
        if categories.intersection({"t-shirt", "shorts", "sweater", "cardigan"}):
            styles.append("casual")
        record = ImageRecord(
            image_id=f"fashionpedia-{image_id}",
            image_path=str(image_path),
            source="fashionpedia",
            styles=styles,
            garments=garments,
            caption=" ".join(f"{garment.color or ''} {garment.category}".strip() for garment in garments),
            confidence="native",
            attribution="Fashionpedia / CVDF",
            extra={"fashionpedia_image_id": image_id, "file_name": image["file_name"]},
        )
        # Prefer torso/outerwear categories for balanced sampling rather than a shoe/accessory
        # that happened to appear first in the raw annotation order.
        selection_priority = [
            "coat", "jacket", "dress", "jumpsuit", "shirt", "t-shirt", "sweater", "cardigan",
            "vest", "pants", "shorts", "skirt", "tie", "shoes", "bag", "hat", "scarf",
        ]
        primary = next((category for category in selection_priority if category in categories), sorted(categories)[0])
        candidates[primary].append(record)

    rng = random.Random(seed)
    for records in candidates.values():
        rng.shuffle(records)
    selected: list[ImageRecord] = []
    categories = sorted(candidates)
    while len(selected) < limit and any(candidates.values()):
        for category in categories:
            if candidates[category] and len(selected) < limit:
                selected.append(candidates[category].pop())
    if len(selected) < limit:
        raise ValueError(f"Only found {len(selected)} Fashionpedia records; expected {limit}.")
    return selected


def select_openimages_candidates(
    image_labels_csv: Path,
    class_descriptions_csv: Path,
    image_info_csv: Path,
    *,
    per_scene: int = 600,
    box_annotations_csv: Path | None = None,
    min_person_area: float = 0.01,
) -> pd.DataFrame:
    """Create an auditable candidate pool from Open Images labels and source URLs.

    The output intentionally over-samples each scene. A VLM and human audit choose the final
    75 images per scene; image-level labels alone are not considered sufficient ground truth.
    """

    # The historic boxable-class CSV has no header, whereas the current full V7 vocabulary does.
    # Reading both forms in this way keeps the command compatible with either source while
    # allowing the much richer full vocabulary to improve the candidate pool.
    classes = pd.read_csv(class_descriptions_csv, header=None, names=["LabelName", "DisplayName"])
    classes = classes[classes["LabelName"].astype(str) != "LabelName"]
    ids_by_name = dict(zip(classes["DisplayName"], classes["LabelName"], strict=False))
    person_id = ids_by_name.get("Person")
    if not person_id:
        raise ValueError("Open Images class descriptions do not include Person")
    scene_ids = {
        scene: {ids_by_name[name]: weight for name, weight in hints.items() if name in ids_by_name}
        for scene, hints in CONTEXT_HINTS.items()
    }
    wanted_ids = {person_id, *(label for labels in scene_ids.values() for label in labels)}
    positives: dict[str, set[str]] = defaultdict(set)
    for chunk in pd.read_csv(image_labels_csv, chunksize=250_000):
        chunk = chunk[(chunk["Confidence"] == 1) & (chunk["LabelName"].isin(wanted_ids))]
        for image_id, label_name in zip(chunk["ImageID"], chunk["LabelName"], strict=False):
            positives[str(image_id)].add(str(label_name))

    rows: list[dict[str, str]] = []
    for image_id, labels in positives.items():
        if person_id not in labels:
            continue
        for scene, labels_for_scene in scene_ids.items():
            evidence_ids = labels.intersection(labels_for_scene)
            if evidence_ids:
                evidence_names = sorted(
                    (str(classes.loc[classes["LabelName"] == label, "DisplayName"].iloc[0]) for label in evidence_ids),
                    key=str.lower,
                )
                rows.append(
                    {
                        "ImageID": image_id,
                        "scene_hint": scene,
                        "scene_score": sum(labels_for_scene[label] for label in evidence_ids),
                        "label_evidence": "; ".join(evidence_names),
                    }
                )
    candidates = pd.DataFrame(rows).drop_duplicates()
    if box_annotations_csv:
        if not 0 <= min_person_area <= 1:
            raise ValueError("min_person_area must be between 0 and 1")
        # Image-level ``Person`` labels include tiny figures, posters, and people on monitors.
        # An independently annotated person box with a meaningful image area is a stronger and
        # still fully native signal that the source contains a retrievable outfit.
        person_areas: dict[str, float] = {}
        for chunk in pd.read_csv(box_annotations_csv, usecols=["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax"], chunksize=250_000):
            people = chunk[chunk["LabelName"] == person_id].copy()
            if people.empty:
                continue
            people["area"] = (people["XMax"] - people["XMin"]) * (people["YMax"] - people["YMin"])
            for image_id, area in people.groupby("ImageID")["area"].max().items():
                person_areas[str(image_id)] = max(person_areas.get(str(image_id), 0.0), float(area))
        candidates["person_box_area"] = candidates["ImageID"].map(person_areas).fillna(0.0)
        candidates = candidates[candidates["person_box_area"] >= min_person_area]
    info = pd.read_csv(image_info_csv)
    # Thumbnails are smaller, much more reliable than stale original Flickr assets, and retain
    # provenance in the manifest.  The original landing page and licence remain alongside them.
    url_col = next((column for column in ("Thumbnail300KURL", "OriginalURL", "URL") if column in info.columns), None)
    if not url_col:
        raise ValueError("Open Images image info must contain Thumbnail300KURL, OriginalURL, or URL")
    joined = candidates.merge(info, on="ImageID", how="inner")
    if url_col == "Thumbnail300KURL":
        # Some metadata rows do not carry a thumbnail even though a source asset is available.
        fallback_columns = [column for column in ("OriginalURL", "URL") if column in joined]
        joined["image_url"] = joined[url_col]
        for fallback in fallback_columns:
            joined["image_url"] = joined["image_url"].fillna(joined[fallback])
    else:
        joined["image_url"] = joined[url_col]
    selected = (
        joined.sort_values(["scene_hint", "scene_score", "ImageID"], ascending=[True, False, True])
        .groupby("scene_hint", group_keys=False)
        .head(per_scene)
    )
    return selected[
        [
            column
            for column in (
                "ImageID",
                "scene_hint",
                "scene_score",
                "label_evidence",
                "person_box_area",
                "image_url",
                "OriginalURL",
                "OriginalLandingURL",
                "License",
                "AuthorProfileURL",
            )
            if column in selected
        ]
    ]


def download_context_candidates(
    candidates_csv: Path,
    destination: Path,
    *,
    timeout: int = 30,
    workers: int = 10,
) -> Path:
    """Download a candidate pool concurrently with image validation and stable provenance.

    The pool can contain one image proposed for more than one scene.  Downloads are de-duplicated
    by ``ImageID`` while each manifest row keeps its own scene hypothesis for the audit stage.
    """

    destination.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(candidates_csv.open(encoding="utf-8")))

    def fetch(image_id: str, image_urls: tuple[str, ...]) -> tuple[str, str, str]:
        target = destination / f"openimages-{image_id}.jpg"
        if target.exists() and target.stat().st_size > 512:
            return image_id, str(target), "ok"
        last_error = "failed: MissingSchema"
        for image_url in image_urls:
            try:
                response = requests.get(
                    image_url,
                    timeout=timeout,
                    headers={"User-Agent": "Glance-fashion-retrieval/1.0 (educational dataset curation)"},
                )
                response.raise_for_status()
                if not response.headers.get("content-type", "").lower().startswith("image/"):
                    raise ValueError("response was not an image")
                # Flickr occasionally serves a plausible HTTP response containing an error document.
                # Verify it before making the file visible to later indexing commands.
                with Image.open(io.BytesIO(response.content)) as image:
                    image.verify()
                target.write_bytes(response.content)
                return image_id, str(target), "ok"
            except (OSError, ValueError, requests.RequestException) as exc:
                last_error = f"failed: {type(exc).__name__}"
        return image_id, "", last_error

    def values_for(row: dict[str, str]) -> tuple[str, ...]:
        values = []
        for column in ("image_url", "OriginalURL"):
            value = str(row.get(column) or "").strip()
            if value and value.lower() != "nan" and value not in values:
                values.append(value)
        return tuple(values)

    unique_urls = {row["ImageID"]: values_for(row) for row in rows}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        fetched = {
            image_id: (local_path, status)
            for image_id, local_path, status in executor.map(lambda item: fetch(*item), unique_urls.items())
        }
    completed: list[dict[str, str]] = []
    for row in rows:
        local_path, status = fetched[row["ImageID"]]
        row["local_path"] = local_path
        row["download_status"] = status
        completed.append(row)
    output = destination / "download_manifest.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in completed for key in row}))
        writer.writeheader()
        writer.writerows(completed)
    return output


def reconcile_context_manifest(candidates_csv: Path, destination: Path) -> Path:
    """Recreate a usable manifest from already-downloaded candidates.

    This makes downloads resumable when a notebook, CI job, or network session is interrupted
    after assets have landed but before the final CSV is written.
    """

    rows = list(csv.DictReader(candidates_csv.open(encoding="utf-8")))
    for row in rows:
        target = destination / f"openimages-{row['ImageID']}.jpg"
        if target.exists() and target.stat().st_size > 512:
            row["local_path"] = str(target)
            row["download_status"] = "ok"
        else:
            row["local_path"] = ""
            row["download_status"] = "missing"
    output = destination / "download_manifest.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    return output


def records_from_context_manifest(manifest_csv: Path) -> list[ImageRecord]:
    """Turn downloaded Open Images candidates into pre-annotation records."""

    records: list[ImageRecord] = []
    for row in csv.DictReader(manifest_csv.open(encoding="utf-8")):
        if row.get("download_status") != "ok" or not row.get("local_path"):
            continue
        image_id = f"openimages-{row['ImageID']}"
        records.append(
            ImageRecord(
                image_id=image_id,
                image_path=row["local_path"],
                source="openimages",
                scene=row.get("scene_hint") or None,
                tags=[tag.strip() for tag in row.get("label_evidence", "").split(";") if tag.strip()],
                caption=(
                    f"Open Images candidate with labels: {row['label_evidence']}"
                    if row.get("label_evidence")
                    else ""
                ),
                confidence="low",
                attribution="Open Images V7" + (f" / {row['AuthorProfileURL']}" if row.get("AuthorProfileURL") else ""),
                extra={
                    "openimages_image_id": row["ImageID"],
                    "license": row.get("License"),
                    "source_url": row.get("OriginalURL") or row.get("image_url"),
                    "landing_url": row.get("OriginalLandingURL"),
                    "scene_score": row.get("scene_score"),
                    "label_evidence": row.get("label_evidence"),
                    "person_box_area": row.get("person_box_area"),
                },
            )
        )
    return records


def select_context_records(records: list[ImageRecord], *, per_scene: int = 75) -> list[ImageRecord]:
    """Select the final balanced context set, favoring manually audited VLM annotations."""

    expected = {"office", "urban_street", "park", "home"}
    selected: list[ImageRecord] = []
    used_image_ids: set[str] = set()
    confidence_rank = {"audited": 4, "native": 3, "high": 2, "medium": 1, "low": 0}

    def numeric_extra(record: ImageRecord, key: str) -> float:
        try:
            return float(record.extra.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    for scene in sorted(expected):
        candidates = [record for record in records if record.scene == scene and record.image_id not in used_image_ids]
        candidates.sort(
            key=lambda record: (
                record.audited,
                confidence_rank[record.confidence],
                numeric_extra(record, "scene_score"),
                numeric_extra(record, "person_box_area"),
                record.image_id,
            ),
            reverse=True,
        )
        if len(candidates) < per_scene:
            raise ValueError(f"Need {per_scene} verified {scene} images, but only found {len(candidates)}")
        chosen = candidates[:per_scene]
        selected.extend(chosen)
        used_image_ids.update(record.image_id for record in chosen)
    return selected


def write_audit_sheet(records: list[ImageRecord], output: Path) -> Path:
    """Emit a concise, editable QA CSV; the reviewer only checks uncertain/context-rich records."""

    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["image_id", "image_path", "scene", "styles", "activities", "tags", "garments_json", "caption", "confidence", "approved", "notes"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "image_id": record.image_id,
                    "image_path": record.image_path,
                    "scene": record.scene or "",
                    "styles": ";".join(record.styles),
                    "activities": ";".join(record.activities),
                    "tags": ";".join(record.tags),
                    "garments_json": json.dumps([garment.model_dump(mode="json") for garment in record.garments]),
                    "caption": record.caption,
                    "confidence": record.confidence,
                    "approved": "",
                    "notes": "",
                }
            )
    return output


def render_context_contact_sheets(
    records: list[ImageRecord],
    output_dir: Path,
    *,
    per_page: int = 24,
) -> list[Path]:
    """Render compact, label-evidence contact sheets for a fast visual context audit.

    The sheets are intentionally a review aid, not a source of annotations.  Reviewers use the
    image plus Open Images label evidence to approve/correct the JSONL/CSV records before those
    fields enter the index.
    """

    if per_page < 1:
        raise ValueError("per_page must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = 4 if per_page <= 16 else 6
    rows = max(1, (per_page + columns - 1) // columns)
    cell_width, cell_height = 250, 215
    thumb_height = 150
    sheets: list[Path] = []
    for scene in sorted({record.scene for record in records if record.scene}):
        scene_records = [record for record in records if record.scene == scene and record.path.exists()]
        scene_records.sort(
            key=lambda record: (
                -(float(record.extra.get("scene_score") or 0)),
                record.image_id,
            )
        )
        for page_offset in range(0, len(scene_records), per_page):
            page = scene_records[page_offset : page_offset + per_page]
            canvas = Image.new("RGB", (columns * cell_width, rows * cell_height), "#f6f0e7")
            draw = ImageDraw.Draw(canvas)
            for index, record in enumerate(page):
                x = (index % columns) * cell_width
                y = (index // columns) * cell_height
                draw.rectangle((x + 4, y + 4, x + cell_width - 4, y + cell_height - 4), fill="white", outline="#c8bda9")
                try:
                    with Image.open(record.path) as source:
                        image = source.convert("RGB")
                        image.thumbnail((cell_width - 16, thumb_height), Image.Resampling.LANCZOS)
                        paste_x = x + (cell_width - image.width) // 2
                        canvas.paste(image, (paste_x, y + 8))
                except OSError:
                    draw.text((x + 8, y + 8), "Unreadable image", fill="#a72b2b")
                short_id = str(record.extra.get("openimages_image_id") or record.image_id).replace("openimages-", "")[:16]
                score = record.extra.get("scene_score")
                draw.text((x + 8, y + thumb_height + 12), f"{short_id}  ·  {scene}  ·  score {score}", fill="#1d2a33")
                evidence = ", ".join(record.tags[:5]) or "No label evidence"
                draw.multiline_text(
                    (x + 8, y + thumb_height + 32),
                    "\n".join(textwrap.wrap(evidence, width=35)[:2]),
                    fill="#50606b",
                    spacing=2,
                )
            page_number = page_offset // per_page + 1
            target = output_dir / f"{scene}-{page_number:02d}.jpg"
            canvas.save(target, quality=88)
            sheets.append(target)
    return sheets


def apply_audit_sheet(records: list[ImageRecord], audit_sheet: Path) -> list[ImageRecord]:
    """Apply explicit reviewer corrections without losing provenance from the original model pass."""

    rows = {row["image_id"]: row for row in csv.DictReader(audit_sheet.open(encoding="utf-8")) if row.get("image_id")}
    merged: list[ImageRecord] = []
    truthy = {"1", "true", "yes", "y", "approved"}
    for record in records:
        row = rows.get(record.image_id)
        if not row:
            merged.append(record)
            continue
        update: dict[str, Any] = {}
        for field in ("scene", "caption"):
            if row.get(field, "").strip():
                update[field] = row[field].strip()
        for field in ("styles", "activities"):
            if row.get(field, "").strip():
                update[field] = [value.strip() for value in row[field].split(";") if value.strip()]
        if row.get("garments_json", "").strip():
            try:
                update["garments"] = [Garment.model_validate(item) for item in json.loads(row["garments_json"])]
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid garments_json for {record.image_id}") from exc
        if row.get("approved", "").strip().lower() in truthy:
            update.update({"audited": True, "confidence": "audited"})
        merged.append(record.model_copy(update=update))
    return merged


def write_corpus(records: list[ImageRecord], path: Path) -> None:
    if len({record.image_id for record in records}) != len(records):
        raise ValueError("corpus contains duplicate image IDs")
    write_jsonl(path, records)
