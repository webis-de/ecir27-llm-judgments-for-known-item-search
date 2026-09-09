import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import click
import ir_datasets


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    text: str


def extract_title(text: str) -> str:
    for delim in ("\t", "\xa0", "  "):
        if delim in text:
            return text.split(delim, 1)[0].strip()
    return text.split("\n", 1)[0].strip()


def parse_qrels(qrels_path: Path) -> dict[str, str]:
    query_to_doc: dict[str, str] = {}
    with qrels_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(
                    f"Invalid qrels line {line_number}: expected 4 columns"
                )

            query_id, _, doc_id, relevance = parts

            if int(relevance) <= 0:
                continue

            if query_id in query_to_doc:
                raise ValueError(
                    f"Query {query_id} has more than one relevant document (line {line_number})"
                )

            query_to_doc[query_id] = doc_id

    return query_to_doc


def fetch_docs_from_ir_datasets(
    dataset_name: str, needed_ids: set[str]
) -> dict[str, DocumentRecord]:
    dataset = ir_datasets.load(dataset_name)
    store = dataset.docs_store()
    records: dict[str, DocumentRecord] = {}

    for doc_id in needed_ids:
        doc = store.get(doc_id)
        if doc is None:
            continue

        text = doc.default_text()
        title = getattr(doc, "title", None) or extract_title(text)
        records[doc_id] = DocumentRecord(doc_id=doc_id, title=title, text=text)

    return records


def fetch_docs_from_json_gz(
    docs_path: Path, needed_ids: set[str]
) -> dict[str, DocumentRecord]:
    records: dict[str, DocumentRecord] = {}

    with gzip.open(docs_path, "rt", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            item = json.loads(line)
            doc_id = str(item.get("doc_id"))

            if doc_id in needed_ids:
                text = item.get("text", "")
                title = item.get("title") or extract_title(text)
                records[doc_id] = DocumentRecord(
                    doc_id=doc_id, title=title, text=text
                )

                if len(records) == len(needed_ids):
                    break

    return records


@click.command()
@click.option(
    "--config-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("qrels.jsonl"),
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
    "--docs-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional path to local .json.gz docs. Bypasses ir_datasets if provided.",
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
    docs_file: Path | None,
    dataset_name: str | None,
    output_file: Path | None,
    overwrite: bool,
) -> None:
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise click.ClickException(
            f"Failed to read config file {config_file}: {error}"
        ) from error

    if source not in config or year not in config[source]:
        raise click.ClickException(f"Missing config for source='{source}', year='{year}'")

    qrels_path = Path(config[source][year])
    if not qrels_path.exists():
        raise click.ClickException(f"Qrels file does not exist: {qrels_path}")

    resolved_output_file = output_file or Path(f"data/targets/{source}-{year}.json")
    if resolved_output_file.exists() and not overwrite:
        raise click.ClickException(
            f"Output file already exists: {resolved_output_file}. Use --overwrite to replace it."
        )

    try:
        query_to_doc = parse_qrels(qrels_path)
    except ValueError as error:
        raise click.ClickException(str(error)) from error

    needed_doc_ids = set(query_to_doc.values())

    try:
        if docs_file:
            found_docs = fetch_docs_from_json_gz(docs_file, needed_doc_ids)
            source_desc = str(docs_file)
        else:
            resolved_dataset_name = dataset_name or f"trec-tot/{year}"
            found_docs = fetch_docs_from_ir_datasets(resolved_dataset_name, needed_doc_ids)
            source_desc = resolved_dataset_name
    except Exception as error:
        raise click.ClickException(f"Failed loading documents: {error}") from error

    targets: dict[str, dict[str, str]] = {}
    for query_id, doc_id in query_to_doc.items():
        doc_record = found_docs.get(doc_id)
        if not doc_record:
            click.secho(
                f"Warning: Document '{doc_id}' for query '{query_id}' not found in {source_desc}. Skipping.",
                fg="yellow",
                err=True,
            )
            continue

        targets[query_id] = {
            "target_doc_id": doc_record.doc_id,
            "target_title": doc_record.title,
            "target_text": doc_record.text,
        }

    resolved_output_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_output_file.write_text(
        json.dumps(targets, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    click.echo(f"Wrote {len(targets)} targets to {resolved_output_file}")


if __name__ == "__main__":
    main()