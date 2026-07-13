"""Reproducible command-line entry points for the indexer and retriever workflows."""

from __future__ import annotations

import random
from pathlib import Path

import typer
from rich import print

from .annotation import MetadataOnlyAnnotator, QwenVisionAnnotator, merge_annotation
from .controlled_probes import build_controlled_probe_records
from .dataset import (
    apply_audit_sheet,
    build_fashionpedia_records,
    download_context_candidates,
    reconcile_context_manifest,
    records_from_context_manifest,
    render_context_contact_sheets,
    select_context_records,
    select_openimages_candidates,
    write_audit_sheet,
    write_corpus,
)
from .demo import build_fixture_service
from .embeddings import make_encoder_pair
from .evaluation import evaluate_with_breakdown, load_qrels, write_metrics
from .experiments import (
    build_fashionpedia_validation_qrels,
    build_hf_fashionpedia_train_records,
    select_fashionpedia_validation_records,
)
from .indexer import index_records
from .io import read_jsonl, write_jsonl
from .schemas import ImageRecord
from .service import RetrievalService
from .settings import get_settings
from .store import QdrantVectorStore
from .training import build_caption_pairs, train_lora

app = typer.Typer(help="Glance fashion retrieval pipeline")


@app.command("curate-fashionpedia")
def curate_fashionpedia(
    annotations: Path = typer.Option(..., exists=True, readable=True),
    images: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(Path("data/processed/fashionpedia_700.jsonl")),
    limit: int = typer.Option(700, min=1),
    seed: int = typer.Option(7),
) -> None:
    records = build_fashionpedia_records(annotations, images, limit=limit, seed=seed)
    write_jsonl(output, records)
    print(f"[green]Wrote {len(records)} native Fashionpedia records to {output}[/green]")


@app.command("curate-fashionpedia-train")
def curate_fashionpedia_train(
    parquet: Path = typer.Option(..., exists=True, readable=True, help="Official Fashionpedia train parquet shard."),
    category_annotations: Path = typer.Option(
        Path("data/raw/fashionpedia/instances_attributes_val2020.json"),
        exists=True,
        readable=True,
        help="Official Fashionpedia category taxonomy JSON.",
    ),
    images: Path = typer.Option(Path("data/raw/fashionpedia/hf_train/images")),
    output: Path = typer.Option(Path("data/processed/fashionpedia_train_5000.jsonl")),
    limit: int = typer.Option(5_000, min=1),
    seed: int = typer.Option(19),
    max_garments: int = typer.Option(4, min=1, max=12),
) -> None:
    """Materialize a category-balanced official train split for the LoRA experiment."""

    records = build_hf_fashionpedia_train_records(
        parquet,
        category_annotations,
        images,
        limit=limit,
        seed=seed,
        max_garments=max_garments,
    )
    write_jsonl(output, records)
    print(f"[green]Wrote {len(records)} disjoint Fashionpedia train records to {output}[/green]")


@app.command("build-fashionpedia-qrels")
def build_fashionpedia_qrels(
    records_path: Path = typer.Option(Path("data/processed/corpus.jsonl"), exists=True, readable=True),
    output: Path = typer.Option(Path("data/evaluation/fashionpedia_val_native.jsonl")),
    minimum_relevant: int = typer.Option(3, min=1),
) -> None:
    """Create held-out Fashionpedia validation qrels with complete in-corpus relevance labels."""

    qrels = build_fashionpedia_validation_qrels(read_jsonl(records_path, ImageRecord), minimum_relevant=minimum_relevant)
    write_jsonl(output, qrels)
    print(f"[green]Wrote {len(qrels)} held-out Fashionpedia validation qrels to {output}[/green]")


@app.command("extract-fashionpedia-validation")
def extract_fashionpedia_validation(
    records_path: Path = typer.Option(Path("data/processed/corpus.jsonl"), exists=True, readable=True),
    output: Path = typer.Option(Path("data/processed/fashionpedia_val_700.jsonl")),
) -> None:
    """Extract the real Fashionpedia validation images for a closed-world relevance benchmark."""

    records = select_fashionpedia_validation_records(read_jsonl(records_path, ImageRecord))
    write_jsonl(output, records)
    print(f"[green]Wrote {len(records)} Fashionpedia validation records to {output}[/green]")


@app.command("select-openimages")
def select_openimages(
    labels: Path = typer.Option(..., exists=True, readable=True),
    classes: Path = typer.Option(..., exists=True, readable=True),
    info: Path = typer.Option(..., exists=True, readable=True),
    boxes: Path | None = typer.Option(None, exists=True, readable=True, help="Optional native box CSV; filters tiny/nonphysical people."),
    min_person_area: float = typer.Option(0.01, min=0, max=1, help="Minimum normalized area for a native Person box."),
    output: Path = typer.Option(Path("data/manifests/openimages_context_candidates.csv")),
    per_scene: int = typer.Option(600, min=75),
) -> None:
    candidates = select_openimages_candidates(
        labels,
        classes,
        info,
        per_scene=per_scene,
        box_annotations_csv=boxes,
        min_person_area=min_person_area,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output, index=False)
    print(f"[green]Wrote {len(candidates)} Open Images candidates to {output}[/green]")


@app.command("download-context")
def download_context(
    candidates: Path = typer.Option(..., exists=True, readable=True),
    destination: Path = typer.Option(Path("data/raw/openimages")),
    workers: int = typer.Option(10, min=1, max=32, help="Concurrent image downloads."),
) -> None:
    manifest = download_context_candidates(candidates, destination, workers=workers)
    print(f"[green]Downloaded candidates; manifest: {manifest}[/green]")


@app.command("reconcile-context")
def reconcile_context(
    candidates: Path = typer.Option(..., exists=True, readable=True),
    destination: Path = typer.Option(Path("data/raw/openimages")),
) -> None:
    manifest = reconcile_context_manifest(candidates, destination)
    print(f"[green]Reconciled local candidate files; manifest: {manifest}[/green]")


@app.command("prepare-context-records")
def prepare_context_records(
    manifest: Path = typer.Option(..., exists=True, readable=True),
    output: Path = typer.Option(Path("data/processed/openimages_unannotated.jsonl")),
) -> None:
    records = records_from_context_manifest(manifest)
    write_jsonl(output, records)
    print(f"[green]Wrote {len(records)} Open Images records to {output}[/green]")


@app.command("render-audit-sheets")
def render_audit_sheets(
    records_path: Path = typer.Option(..., exists=True, readable=True),
    output: Path = typer.Option(Path("data/audits/contact_sheets")),
    per_page: int = typer.Option(24, min=1, max=48),
) -> None:
    sheets = render_context_contact_sheets(read_jsonl(records_path, ImageRecord), output, per_page=per_page)
    print(f"[green]Rendered {len(sheets)} audit contact sheets to {output}[/green]")


@app.command("build-controlled-probes")
def build_controlled_probes(
    images: Path = typer.Option(Path("data/raw/synthetic"), exists=True, file_okay=False),
    output: Path = typer.Option(Path("data/processed/controlled_probes.jsonl")),
) -> None:
    records = build_controlled_probe_records(images)
    write_jsonl(output, records)
    print(f"[green]Wrote {len(records)} controlled, training-excluded probe records to {output}[/green]")


@app.command("annotate")
def annotate(
    records_path: Path = typer.Option(..., exists=True, readable=True),
    output: Path = typer.Option(...),
    qwen: bool = typer.Option(False, help="Use Qwen2.5-VL rather than the non-hallucinatory metadata fallback."),
    audit_sheet: Path | None = typer.Option(None),
    audit_count: int = typer.Option(150, min=0),
) -> None:
    records = read_jsonl(records_path, ImageRecord)
    annotator = QwenVisionAnnotator() if qwen else MetadataOnlyAnnotator()
    enriched = []
    failures = 0
    for record in records:
        try:
            enriched.append(merge_annotation(record, annotator.annotate(Path(record.image_path))))
        except Exception as exc:
            failures += 1
            print(f"[yellow]Skipped annotation for {record.image_id}: {exc}[/yellow]")
            enriched.append(record)
    write_jsonl(output, enriched)
    if audit_sheet:
        rng = random.Random(7)
        sample = enriched.copy()
        rng.shuffle(sample)
        write_audit_sheet(sample[:audit_count], audit_sheet)
        print(f"[green]Wrote audit sheet for {min(audit_count, len(sample))} records to {audit_sheet}[/green]")
    print(f"[green]Annotated {len(enriched) - failures}/{len(enriched)} records -> {output}[/green]")


@app.command("apply-audit")
def apply_audit(
    records_path: Path = typer.Option(..., exists=True, readable=True),
    audit_sheet: Path = typer.Option(..., exists=True, readable=True),
    output: Path = typer.Option(...),
) -> None:
    records = apply_audit_sheet(read_jsonl(records_path, ImageRecord), audit_sheet)
    write_jsonl(output, records)
    audited = sum(record.audited for record in records)
    print(f"[green]Applied audit decisions: {audited}/{len(records)} records are audited -> {output}[/green]")


@app.command("assemble-corpus")
def assemble_corpus(
    fashionpedia: Path = typer.Option(..., exists=True, readable=True),
    context: Path = typer.Option(..., exists=True, readable=True),
    controlled_probes: Path | None = typer.Option(None, exists=True, readable=True, help="Optional disclosed held-out probes; selected within the 300 context slots."),
    output: Path = typer.Option(Path("data/processed/corpus.jsonl")),
) -> None:
    fashion_records = read_jsonl(fashionpedia, ImageRecord)
    context_records = read_jsonl(context, ImageRecord)
    if controlled_probes:
        context_records.extend(read_jsonl(controlled_probes, ImageRecord))
    if len(fashion_records) != 700:
        raise typer.BadParameter("Fashionpedia input must contain exactly 700 records", param_hint="--fashionpedia")
    selected_context = select_context_records(context_records, per_scene=75)
    corpus = fashion_records + selected_context
    if len(corpus) != 1000:
        raise RuntimeError("Corpus composition invariant failed")
    write_corpus(corpus, output)
    print(f"[green]Wrote 1,000-image corpus to {output}[/green]")


@app.command("train-lora")
def train_lora_command(
    records_path: Path = typer.Option(..., exists=True, readable=True),
    output: Path = typer.Option(Path("artifacts/fashionclip-lora")),
    base_model: str | None = typer.Option(
        None,
        help="Local FashionCLIP snapshot directory; defaults to GLANCE_FASHION_MODEL.",
    ),
    epochs: int = typer.Option(5, min=1),
    batch_size: int = typer.Option(8, min=1),
    resume_from: Path | None = typer.Option(None, exists=True, file_okay=False, help="Existing adapter/checkpoint directory."),
    start_batch: int | None = typer.Option(None, min=0, help="Optional deterministic batch offset override."),
    max_batches: int | None = typer.Option(None, min=1, help="Checkpoint after this many batches; resume to continue."),
    seed: int = typer.Option(19, help="Deterministic train-pair order."),
) -> None:
    records = read_jsonl(records_path, ImageRecord)
    settings = get_settings()
    metrics = train_lora(
        build_caption_pairs(records),
        output_dir=output,
        model_name=base_model or settings.fashion_model,
        epochs=epochs,
        batch_size=batch_size,
        resume_from=resume_from,
        start_batch=start_batch,
        max_batches=max_batches,
        seed=seed,
    )
    print(f"[green]LoRA complete: {metrics}[/green]")


@app.command("index")
def index(
    records_path: Path = typer.Option(Path("data/processed/corpus.jsonl"), exists=True, readable=True),
    crop_dir: Path = typer.Option(Path("data/processed/crops")),
    output: Path | None = typer.Option(None, help="Optional crop-enriched JSONL output; defaults to updating the input file."),
    recreate: bool = typer.Option(False, help="Recreate Qdrant collections before indexing."),
    qdrant_url: str | None = typer.Option(None),
    fashion_adapter: Path | None = typer.Option(None, exists=True, file_okay=False, help="Optional PEFT FashionCLIP adapter."),
    batch_size: int = typer.Option(32, min=1, help="Embedding and Qdrant upsert batch size."),
    start: int = typer.Option(0, min=0, help="Record offset for resumable shard indexing."),
    limit: int | None = typer.Option(None, min=1, help="Maximum records in this resumable index shard."),
) -> None:
    settings = get_settings()
    if fashion_adapter:
        settings = settings.model_copy(update={"fashion_adapter": str(fashion_adapter)})
    all_records = read_jsonl(records_path, ImageRecord)
    records = all_records[start : start + limit if limit else None]
    if not records:
        raise typer.BadParameter("The selected index shard is empty.", param_hint="--start")
    encoders = make_encoder_pair(
        settings.generic_model,
        settings.fashion_model,
        settings.device,
        settings.fashion_adapter,
    )
    store = QdrantVectorStore(qdrant_url or settings.qdrant_url)
    try:
        enriched, stats = index_records(
            records,
            store=store,
            encoders=encoders,
            crop_dir=crop_dir,
            recreate=recreate,
            batch_size=batch_size,
        )
    finally:
        store.close()
    if output:
        write_jsonl(output, enriched)
    elif start == 0 and limit is None:
        write_jsonl(records_path, enriched)
    print(
        f"[green]Indexed shard {start}:{start + len(records)} — {stats.image_points} images and "
        f"{stats.garment_points} garment crops ({stats.skipped_without_crop} skipped).[/green]"
    )


@app.command("evaluate")
def evaluate(
    qrels: Path = typer.Option(Path("data/evaluation/gold_queries.jsonl"), exists=True, readable=True),
    output: Path = typer.Option(Path("artifacts/evaluation/full_system.json")),
    records_path: Path | None = typer.Option(None),
    qdrant_url: str | None = typer.Option(None),
    fashion_adapter: Path | None = typer.Option(None, exists=True, file_okay=False, help="Optional PEFT FashionCLIP adapter."),
) -> None:
    settings = get_settings()
    updates: dict[str, object] = {}
    if records_path:
        updates["records_path"] = records_path
    if qdrant_url:
        updates["qdrant_url"] = qdrant_url
    if fashion_adapter:
        updates["fashion_adapter"] = str(fashion_adapter)
    if updates:
        settings = settings.model_copy(update=updates)
    service = RetrievalService.from_settings(settings)
    try:
        metrics = evaluate_with_breakdown(service.retriever, load_qrels(qrels))
    finally:
        service.close()
    write_metrics(metrics, output)
    print(f"[green]Evaluation metrics -> {output}: {metrics}[/green]")


@app.command("serve")
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    fixture: bool = typer.Option(False, help="Run the self-contained visual fixture instead of the real Qdrant corpus."),
) -> None:
    import uvicorn

    if fixture:
        from .api import create_app

        demo_service = build_fixture_service(Path("static/generated/demo_fixture"))
        uvicorn.run(create_app(demo_service), host=host, port=port, reload=False)
    else:
        uvicorn.run("glance_retrieval.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
