#!/usr/bin/env python3

import gzip
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, TextIO

import click
from umbrela.utils.common_utils import parse_fewshot_response


@dataclass(frozen=True)
class ParsedJudgment:
    query_id: str
    doc_id: str
    relevance: int
    valid: bool


def open_input(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_judgment_records(input_file: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with open_input(input_file) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise click.ClickException(
                    f"Invalid input record on line {line_number}: {error}"
                ) from error
            yield line_number, record


def parse_judgment_record(line_number: int, record: dict[str, Any]) -> ParsedJudgment:
    for field in ("query_id", "doc_id", "judgment"):
        if field not in record:
            raise click.ClickException(
                f"Record on line {line_number} is missing required field {field!r}."
            )

    query = str(record.get("query", ""))
    passage = str(record.get("text", ""))
    relevance, valid = parse_fewshot_response(
        str(record["judgment"]), passage, query
    )
    return ParsedJudgment(
        query_id=str(record["query_id"]),
        doc_id=str(record["doc_id"]),
        relevance=relevance,
        valid=bool(valid),
    )


def generate_qrels(
    input_file: Path,
) -> tuple[list[ParsedJudgment], int]:
    judgments: list[ParsedJudgment] = []
    invalid_count = 0

    for line_number, record in read_judgment_records(input_file):
        judgment = parse_judgment_record(line_number, record)
        if not judgment.valid:
            invalid_count += 1
        judgments.append(judgment)

    return judgments, invalid_count


def format_qrel_line(judgment: ParsedJudgment) -> str:
    return f"{judgment.query_id} 0 {judgment.doc_id} {judgment.relevance}"


def write_qrels(judgments: list[ParsedJudgment], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as output:
        for judgment in judgments:
            output.write(format_qrel_line(judgment) + "\n")


def default_output_path(input_file: Path) -> Path:
    name = input_file.name
    for suffix in (".jsonl.gz", ".json.gz", ".jsonl", ".json"):
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            break
    else:
        stem = input_file.stem

    return input_file.with_name(f"{stem}.qrels")


@click.command()
@click.argument(
    "input_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--output",
    "output_file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Path to write the qrels file to. Defaults to INPUT_FILE with a "
    ".qrels extension.",
)
@click.option("--overwrite", is_flag=True, help="Replace an existing output file.")
def main(input_file: Path, output_file: Path | None, overwrite: bool) -> None:
    """Generate a TREC-style qrels file from the judgments in INPUT_FILE.

    INPUT_FILE must contain the JSONL(.gz) output produced by
    run_llm_judgments.py, i.e. one JSON record per line with at least the
    fields `query_id`, `doc_id`, and `judgment`. The raw LLM judgment text
    is parsed into an integer relevance label using Umbrela's
    `parse_fewshot_response`.
    """
    if output_file is None:
        output_file = default_output_path(input_file)

    if output_file.exists() and not overwrite:
        raise click.ClickException(
            f"Output file already exists: {output_file}. Use --overwrite to replace it."
        )

    judgments, invalid_count = generate_qrels(input_file)
    write_qrels(judgments, output_file)

    click.echo(f"Wrote {len(judgments)} qrels to {output_file}")
    if invalid_count:
        click.echo(
            f"{invalid_count} judgment(s) could not be parsed and default to 0",
            err=True,
        )

    relevance_counts = Counter(judgment.relevance for judgment in judgments)
    for relevance in sorted(relevance_counts):
        click.echo(f"  relevance {relevance}: {relevance_counts[relevance]}")


if __name__ == "__main__":
    main()
