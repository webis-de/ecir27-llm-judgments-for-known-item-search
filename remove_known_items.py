#!/usr/bin/env python3

"""Remove known items from every non-"original" qrels file and every run.

TREC "Tip of the Tongue" (ToT) years map to this repository's directories as
follows: trec32 = 2023, trec33 = 2024, trec34 = 2025. A query's "known item"
is the document judged relevant (relevance > 0) for that query in the
original TREC qrels for its year (data/original-qrels/, registered as
"original" in qrels.jsonl).

For every TREC ToT year, this script:

* Cleans every raw run found under
  data/unprocessed/trec-system-runs/results/trecXX/ (deduplicating per-query
  documents and recomputing ranks, like run-trec-eval does), then removes
  each query's known item from it and recomputes ranks again, writing the
  result to data/known-item-removed/runs-cleaned/trecXX/<run-name>.run.
* For every qrels set registered in qrels.jsonl other than "original",
  removes each query's known item from it, writing the result to
  data/known-item-removed/qrels/<qrels-name>/trecXX.qrels.
"""

import gzip
import importlib.machinery
import importlib.util
import json
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import click
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
RUNS_ROOT = REPO_ROOT / "data" / "unprocessed" / "trec-system-runs" / "results"
QRELS_INDEX_FILE = REPO_ROOT / "qrels.jsonl"
OUTPUT_ROOT = REPO_ROOT / "data" / "known-item-removed"
OUTPUT_RUNS_ROOT = OUTPUT_ROOT / "runs-cleaned"
OUTPUT_QRELS_ROOT = OUTPUT_ROOT / "qrels"

YEAR_OF_TREC = {
    "trec32": "2023",
    "trec33": "2024",
    "trec34": "2025",
}

TRUTH_QRELS_NAME = "original"


def _load_run_trec_eval_module():
    """Dynamically load run-trec-eval (no .py suffix) to reuse clean_run_lines."""
    loader = importlib.machinery.SourceFileLoader("run_trec_eval", str(REPO_ROOT / "run-trec-eval"))
    spec = importlib.util.spec_from_file_location("run_trec_eval", REPO_ROOT / "run-trec-eval", loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def load_qrels_index() -> dict[str, dict[str, str]]:
    """Load qrels.jsonl: {qrels-name: {year: path-to-qrels-file}}."""
    with QRELS_INDEX_FILE.open(encoding="utf-8") as file:
        return json.load(file)


def parse_qrels_line(line: str) -> tuple[str, str, int] | None:
    """Parse a TREC-style qrels line into (query_id, doc_id, relevance)."""
    fields = line.split()
    if len(fields) < 4:
        return None
    query_id, _iteration, doc_id, relevance = fields[:4]
    return query_id, doc_id, int(relevance)


def load_known_items(qrels_lines: Iterable[str]) -> dict[str, set[str]]:
    """Map each query_id to the set of doc_ids judged relevant (relevance > 0)."""
    known_items: dict[str, set[str]] = {}
    for line in qrels_lines:
        parsed = parse_qrels_line(line)
        if parsed is None:
            continue
        query_id, doc_id, relevance = parsed
        if relevance > 0:
            known_items.setdefault(query_id, set()).add(doc_id)
    return known_items


def load_known_items_from_file(qrels_file: Path) -> dict[str, set[str]]:
    with qrels_file.open(encoding="utf-8") as file:
        return load_known_items(file)


def remove_known_items_from_qrels(
    qrels_lines: Iterable[str], known_items: dict[str, set[str]]
) -> list[str]:
    """Return qrels lines with each query's known item(s) removed."""
    result: list[str] = []
    for line in qrels_lines:
        parsed = parse_qrels_line(line)
        if parsed is None:
            continue
        query_id, doc_id, _relevance = parsed
        if doc_id in known_items.get(query_id, set()):
            continue
        result.append(line.strip())
    return result


def remove_known_items_from_run(
    run_lines: Iterable[str], known_items: dict[str, set[str]]
) -> list[str]:
    """Return run lines with each query's known item(s) removed and ranks recomputed.

    Expects `run_lines` to already be deduplicated per (query, document), e.g.
    the output of run-trec-eval's `clean_run_lines`.
    """
    topics: "OrderedDict[str, list[tuple[str, str, str]]]" = OrderedDict()
    for line in run_lines:
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 6:
            continue
        qid, _q0, doc_id, _rank, score, run_id = fields[:6]
        if doc_id in known_items.get(qid, set()):
            continue
        topics.setdefault(qid, []).append((doc_id, score, run_id))

    result: list[str] = []
    for qid, docs in topics.items():
        for rank, (doc_id, score, run_id) in enumerate(docs, start=1):
            result.append(f"{qid} Q0 {doc_id} {rank} {score} {run_id}")
    return result


def write_lines(lines: list[str], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def qrels_files_for(
    trec_name: str, qrels_index: dict[str, dict[str, str]]
) -> list[tuple[str, Path]]:
    """Return (qrels-name, qrels-file) pairs available for a given trec year."""
    year = YEAR_OF_TREC[trec_name]
    pairs = []
    for qrels_name, paths_by_year in qrels_index.items():
        path = paths_by_year.get(year)
        if path is not None:
            pairs.append((qrels_name, REPO_ROOT / path))
    return sorted(pairs)


def process_qrels_files(trec_names: tuple[str, ...]) -> int:
    """Write known-item-removed copies of every non-"original" qrels file.

    Returns the number of qrels files written.
    """
    qrels_index = load_qrels_index()
    jobs = []
    for trec_name in trec_names:
        original_path = qrels_index.get(TRUTH_QRELS_NAME, {}).get(YEAR_OF_TREC[trec_name])
        if original_path is None:
            click.echo(f"warning: no original qrels for {trec_name}, skipping", err=True)
            continue
        known_items = load_known_items_from_file(REPO_ROOT / original_path)

        for qrels_name, qrels_file in qrels_files_for(trec_name, qrels_index):
            if qrels_name == TRUTH_QRELS_NAME:
                continue
            output_file = OUTPUT_QRELS_ROOT / qrels_name / f"{trec_name}.qrels"
            jobs.append((qrels_file, known_items, output_file))

    for qrels_file, known_items, output_file in tqdm(jobs, desc="Removing known items from qrels", unit="file"):
        with qrels_file.open(encoding="utf-8") as file:
            filtered = remove_known_items_from_qrels(file, known_items)
        write_lines(filtered, output_file)

    return len(jobs)


def run_files_for(trec_name: str) -> list[Path]:
    trec_dir = RUNS_ROOT / trec_name
    if not trec_dir.is_dir():
        return []
    return sorted(trec_dir.rglob("input.*.gz"))


def process_run_files(trec_names: tuple[str, ...]) -> int:
    """Write known-item-removed, cleaned copies of every run.

    Returns the number of run files written.
    """
    qrels_index = load_qrels_index()
    run_trec_eval = _load_run_trec_eval_module()

    jobs = []
    for trec_name in trec_names:
        original_path = qrels_index.get(TRUTH_QRELS_NAME, {}).get(YEAR_OF_TREC[trec_name])
        if original_path is None:
            click.echo(f"warning: no original qrels for {trec_name}, skipping", err=True)
            continue
        known_items = load_known_items_from_file(REPO_ROOT / original_path)

        for run_file in run_files_for(trec_name):
            run_name = run_trec_eval.run_output_name(run_file)
            output_file = OUTPUT_RUNS_ROOT / trec_name / f"{run_name}.run"
            jobs.append((run_file, known_items, output_file))

    for run_file, known_items, output_file in tqdm(jobs, desc="Removing known items from runs", unit="run"):
        with gzip.open(run_file, "rt", encoding="utf-8") as source:
            raw_lines = source.readlines()
        cleaned_lines = run_trec_eval.clean_run_lines(raw_lines)
        filtered_lines = remove_known_items_from_run(cleaned_lines, known_items)
        write_lines(filtered_lines, output_file)

    return len(jobs)


@click.command()
def main() -> None:
    trec_names = ("trec32", "trec33", "trec34")
    qrels_count = process_qrels_files(trec_names)
    run_count = process_run_files(trec_names)
    click.echo(
        f"Done. {qrels_count} qrels file(s) and {run_count} run(s) written under {OUTPUT_ROOT}/."
    )


if __name__ == "__main__":
    main()
