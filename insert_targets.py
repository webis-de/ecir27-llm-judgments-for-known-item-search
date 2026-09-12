from pathlib import Path
import gzip
import json
import click
from tqdm import tqdm


def resolve_batch_path(batch_file: Path | None, pool: Path | None) -> Path:
    if batch_file:
        return batch_file
    if pool:
        return Path(
            str(pool)
            .replace("pools", "judgment-batches")
            .replace("pool.json", "batch.json.gz")
        )
    raise click.UsageError("Specify either --batch-file or --pool.")


def resolve_targets_path(targets_file: Path | None, year: str | None) -> Path:
    if targets_file:
        return targets_file
    if year:
        return Path(f"data/targets/original-{year}.json")
    raise click.UsageError(
        "Specify either --targets-file or --year (e.g. --year 2023)."
    )


@click.command()
@click.option(
    "--batch-file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Direct path to the existing batch.json.gz.",
)
@click.option(
    "--pool",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Path to pool.json (used to infer batch.json.gz).",
)
@click.option(
    "--year",
    type=click.Choice(["2023", "2024", "2025"]),
    help="Benchmark year to load data/targets/original-<year>.json.",
)
@click.option(
    "--targets-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Explicit path to targets JSON file.",
)
@click.option(
    "--target-key",
    type=str,
    default="target_title",
    show_default=True,
    help="Key to extract from the target entry ('target_title', 'target_text', 'target_doc_id', or 'all').",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output path. If omitted, updates the batch file in place.",
)
def main(
    batch_file: Path | None,
    pool: Path | None,
    year: str | None,
    targets_file: Path | None,
    target_key: str,
    output_file: Path | None,
) -> None:
    src_batch = resolve_batch_path(batch_file, pool)
    if not src_batch.exists():
        raise click.ClickException(f"Batch file not found: {src_batch}")

    resolved_targets_file = resolve_targets_path(targets_file, year)
    if not resolved_targets_file.exists():
        raise click.ClickException(
            f"Targets file not found: {resolved_targets_file}"
        )

    click.echo(f"Loading targets from {resolved_targets_file}...")
    raw_targets = json.loads(resolved_targets_file.read_text(encoding="utf-8"))

    targets_lookup: dict[str, str | dict] = {}
    for qid, data in raw_targets.items():
        str_qid = str(qid)
        if isinstance(data, dict) and target_key != "all":
            targets_lookup[str_qid] = data.get(target_key, "")
        else:
            targets_lookup[str_qid] = data

    click.echo(f"Loaded {len(targets_lookup)} target mappings.")

    target_out = output_file or src_batch
    click.echo(f"Will write to {target_out}...")
    temp_out = target_out.with_name(f"{target_out.name}.tmp.gz")
    temp_out.parent.mkdir(parents=True, exist_ok=True)

    matched = 0
    missing = 0
    total = 0

    with gzip.open(src_batch, "rt", encoding="utf-8") as fin, gzip.open(
        temp_out, "wt", encoding="utf-8"
    ) as fout:
        for line in tqdm(fin, desc=f"Updating {src_batch.name}"):
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            qid = str(record.get("query_id"))

            if qid in targets_lookup:
                target_val = targets_lookup[qid]
                matched += 1
            else:
                target_val = ""
                missing += 1

            reordered = {
                "query_id": record.get("query_id"),
                "query": record.get("query"),
                "target_item": target_val,
                "doc_id": record.get("doc_id"),
                "text": record.get("text"),
            }

            for k, v in record.items():
                if k not in reordered:
                    reordered[k] = v

            fout.write(json.dumps(reordered, ensure_ascii=False) + "\n")
            total += 1

    temp_out.replace(target_out)
    click.echo(
        f"Finished. Total records: {total} | Targets added: {matched} | Missing: {missing}"
    )


if __name__ == "__main__":
    main()