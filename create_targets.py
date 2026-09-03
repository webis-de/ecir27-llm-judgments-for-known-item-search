import json
from pathlib import Path

import click
import ir_datasets


def extract_targets(
    qrels_path: Path,
    dataset_name: str,
) -> dict[str, dict[str, str]]:
    dataset = ir_datasets.load(dataset_name)
    docs_store = dataset.docs_store()
    targets: dict[str, dict[str, str]] = {}

    with qrels_path.open("r", encoding="utf-8") as qrels_file:
        for line_number, line in enumerate(qrels_file, start=1):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(
                    f"Invalid qrels line {line_number}: expected 4 columns"
                )

            query_id, _, doc_id, relevance = parts

            if int(relevance) <= 0:
                continue

            if query_id in targets:
                raise ValueError(
                    f"Query {query_id} has more than one relevant document (line {line_number})"
                )

            target_doc = docs_store.get(doc_id)
            if target_doc is None:
                raise ValueError(
                    f"Document {doc_id} on line {line_number} not found in {dataset_name}"
                )

            title = getattr(target_doc, "title", "") or ""

            targets[query_id] = {
                "target_doc_id": doc_id,
                "target_title": title,
                "target_text": target_doc.default_text(),
            }

    return targets


@click.command()
@click.option(
    "--config-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("data/qrels.json"),
    show_default=True,
    help="Path to the JSON mapping file containing qrels configurations.",
)
@click.option(
    "--source",
    type=click.Choice(["original", "umbrela-bing"], case_sensitive=False),
    default="original",
    show_default=True,
    help="Qrels source group to load from the JSON config.",
)
@click.option(
    "--year",
    type=click.Choice(["2023", "2024", "2025"]),
    required=True,
    help="Benchmark year to extract targets for.",
)
@click.option(
    "--dataset-name",
    type=str,
    default=None,
    help="ir_datasets identifier (defaults to 'trec-tot/<year>').",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output JSON path (defaults to 'data/targets/<source>-<year>.json').",
)
@click.option("--overwrite", is_flag=True, help="Replace an existing output file.")
def main(
    config_file: Path,
    source: str,
    year: str,
    dataset_name: str | None,
    output_file: Path | None,
    overwrite: bool,
) -> None:
    """Extract relevant target documents from qrels using ir_datasets."""
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise click.ClickException(f"Failed to read config file {config_file}: {error}") from error

    if source not in config:
        raise click.ClickException(
            f"Source '{source}' not found in {config_file}. Available: {list(config.keys())}"
        )
    if year not in config[source]:
        raise click.ClickException(
            f"Year '{year}' not found for source '{source}'. Available: {list(config[source].keys())}"
        )

    qrels_path = Path(config[source][year])
    if not qrels_path.exists():
        raise click.ClickException(f"Qrels file does not exist: {qrels_path}")

    resolved_dataset_name = dataset_name or f"trec-tot/{year}"
    resolved_output_file = output_file or Path(f"data/targets/{source}-{year}.json")

    if resolved_output_file.exists() and not overwrite:
        raise click.ClickException(
            f"Output file already exists: {resolved_output_file}. Use --overwrite to replace it."
        )

    try:
        targets = extract_targets(qrels_path, resolved_dataset_name)
    except (OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error

    resolved_output_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_output_file.write_text(
        json.dumps(targets, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    click.echo(f"Wrote {len(targets)} targets to {resolved_output_file}")


if __name__ == "__main__":
    main()