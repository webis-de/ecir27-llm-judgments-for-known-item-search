#!/usr/bin/env python3

"""Write the measure-correlations LaTeX table from existing trec_eval data.

For every judge (qrels set) we have evaluations for under data/trec-evals/
(e.g. "original" and "umbrela-bing", but not the known-item-removed
variants), this reads that judge's trec_eval leaderboard from
data/trec-evals/<judge>/trecXX/ for every TREC ToT year (trec32/trec33/
trec34) and computes the correlation between the system rankings induced by
every pair of evaluation measures in MEASURES (see plot-measure-correlations.py
for the rationale behind that measure selection), for every correlation
coefficient in CORRELATIONS. Each table cell averages the correlation over
the three TREC years.

The table has one row per judge, for a single correlation coefficient (TauAP
by default). Use --correlation to pick a different coefficient.

This script performs no new evaluation beyond the measure-correlation
computation itself; it reads the already-computed trec_eval leaderboards
from data/trec-evals/ and prints the LaTeX table to stdout.
"""

import io
import statistics
from contextlib import redirect_stdout
from pathlib import Path

import click
from autojudge_evaluate.evaluation import LeaderboardEvaluator

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_EVALS_ROOT = REPO_ROOT / "data" / "trec-evals"

# Subdirectories of data/trec-evals/ that are not themselves a judge's
# leaderboard (known-item-removed instead nests one subdirectory per judge).
NON_JUDGE_DIRS = {"known-item-removed"}

# (TREC ToT directory name, short year label; unused in the table itself, but
# kept for parity with write-table-ranking-correlations.py's structure)
TREC_YEARS = ["trec32", "trec33", "trec34"]

# Evaluation measures to compare, in display order, mapped to their
# trec_eval field name (see run-trec-eval's MEASURES).
MEASURES = [
    ("recip_rank", "MRR"),
    ("ndcg_cut_10", "nDCG@10"),
    ("ndcg_cut_1000", "nDCG@1000"),
    ("recall_1000", "Recall@1000"),
]

# All measure pairs considered, in the order they appear as table columns.
MEASURE_PAIRS = [
    (measure_a, measure_b)
    for index, (measure_a, _label_a) in enumerate(MEASURES)
    for measure_b, _label_b in MEASURES[index + 1:]
]

# Correlation fields available, mapped to the display name used in the
# table's caption.
CORRELATION_DISPLAY_NAMES = {
    "tauap_b": "TauAP",
    "kendall": "Kendall's Tau",
    "kendall@10": "Kendall's Tau@10",
    "pearson": "Pearson",
    "spearman": "Spearman",
}
# Correlation coefficient shown in the table by default.
DEFAULT_CORRELATION = "tauap_b"


def header_label(measure: str) -> str:
    """Display label for a measure in the table header, without the "@1000" cutoff.

    Dropping the "@1000" suffix (but keeping e.g. "@10") shortens the column
    headers; "@1000" is the only cutoff shared by multiple measures here, so
    it carries little distinguishing information in this table.
    """
    return dict(MEASURES)[measure].replace("@1000", "")


def column_header(measure_a: str, measure_b: str) -> str:
    """Build a two-row "A / B" column header from two measure field names.

    Uses \\shortstack (LaTeX core, no extra package needed) to stack the two
    measure labels so the header doesn't become too wide.
    """
    label_a = header_label(measure_a)
    label_b = header_label(measure_b)
    return rf"\shortstack{{{label_a} \\ {label_b}}}"


TABLE_TEMPLATE = r"""\begin{table}[t]
\centering
\caption{The __CORRELATION__ correlation between the system rankings induced by different pairs of evaluation measures, for every judge, averaged over the three ToT corpora from TREC~32, TREC~33, and TREC~34.}
\label{table-measure-correlations}
\renewcommand{\tabcolsep}{3pt}
\begin{tabular}{@{}l__COLSPEC__@{}}

\toprule

\textbf{Judge} & __HEADER__ \\

\midrule

__ROWS__

\bottomrule
\end{tabular}
\end{table}
"""


def judges_in(evals_root: Path) -> list[str]:
    """List every judge (qrels set) name with a leaderboard under evals_root."""
    return sorted(
        path.name
        for path in evals_root.iterdir()
        if path.is_dir() and path.name not in NON_JUDGE_DIRS
    )


def compute_measure_correlations(
    eval_dir: Path, correlation_field: str
) -> dict[tuple[str, str], float]:
    """Compute {(measure_a, measure_b): value} for one track."""
    measure_fields = {field for field, _label in MEASURES}
    evaluator = LeaderboardEvaluator(
        truth_leaderboard=eval_dir,
        truth_format="trec_eval",
        eval_format="trec_eval",
        correlation_methods=[correlation_field],
        on_missing="warn",
    )
    with redirect_stdout(io.StringIO()):
        correlations = evaluator.evaluate(eval_dir)

    results: dict[tuple[str, str], float] = {}
    for (truth_measure, eval_measure), values in correlations.items():
        if truth_measure not in measure_fields or eval_measure not in measure_fields:
            continue
        pair = (truth_measure, eval_measure)
        if pair not in MEASURE_PAIRS:
            pair = (eval_measure, truth_measure)
        if pair not in MEASURE_PAIRS:
            continue
        results[pair] = values[correlation_field]

    return results


def collect_scores(
    evals_root: Path, judge_names: list[str], correlation_field: str
) -> dict[str, dict[tuple[str, str], list[float]]]:
    """Collect scores[judge][measure_pair] = [values per track]."""
    scores: dict[str, dict[tuple[str, str], list[float]]] = {}

    for judge_name in judge_names:
        judge_scores: dict[tuple[str, str], list[float]] = {}
        for trec_name in TREC_YEARS:
            eval_dir = evals_root / judge_name / trec_name
            if not eval_dir.is_dir():
                raise click.ClickException(f"Missing eval directory: {eval_dir}")
            track_results = compute_measure_correlations(eval_dir, correlation_field)
            for pair, value in track_results.items():
                judge_scores.setdefault(pair, []).append(value)

        scores[judge_name] = judge_scores

    return scores


def judge_display_name(judge_name: str) -> str:
    """Derive a human-readable display name from a qrels/judge name.

    Judge names are expected to follow the "<judge>-<prompt>" convention used
    in qrels.jsonl (e.g. "umbrela-bing"); the part before the first hyphen
    identifies the judging method and is used as the display name.
    """
    return judge_name.split("-")[0].capitalize()


def format_score(values: list[float] | None) -> str:
    if not values:
        return "--"
    return f"{statistics.mean(values):.2f}"


def format_judge_row(
    judge_name: str,
    judge_scores: dict[tuple[str, str], list[float]],
) -> str:
    """Format one table row: judge name, then the score columns."""
    cells = [judge_display_name(judge_name)]
    for pair in MEASURE_PAIRS:
        cells.append(format_score(judge_scores.get(pair)))

    return " & ".join(cells) + r" \\"


def render_table(
    scores: dict[str, dict[tuple[str, str], list[float]]],
    correlation_field: str,
) -> str:
    """Render the table with one row per judge for the given correlation field."""
    rows = "\n\n".join(
        format_judge_row(judge_name, scores[judge_name]) for judge_name in sorted(scores)
    )
    colspec = "c" * len(MEASURE_PAIRS)
    header = " & ".join(column_header(a, b) for a, b in MEASURE_PAIRS)

    table = TABLE_TEMPLATE.replace("__ROWS__", rows)
    table = table.replace("__COLSPEC__", colspec)
    table = table.replace("__HEADER__", header)
    table = table.replace("__CORRELATION__", CORRELATION_DISPLAY_NAMES[correlation_field])
    return table


@click.command()
@click.option(
    "--evals-root",
    default=DEFAULT_EVALS_ROOT,
    show_default=True,
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    help="Directory with one subdirectory per judge, each containing one trecXX/ "
    "subdirectory of trec_eval .eval files per track.",
)
@click.option(
    "--correlation",
    "correlation_field",
    default=DEFAULT_CORRELATION,
    show_default=True,
    type=click.Choice(sorted(CORRELATION_DISPLAY_NAMES), case_sensitive=False),
    help="Which correlation coefficient to show in the table.",
)
def main(evals_root: Path, correlation_field: str) -> None:
    judge_names = judges_in(evals_root)
    if not judge_names:
        raise click.ClickException(f"No judge leaderboards found under {evals_root}.")

    scores = collect_scores(evals_root, judge_names, correlation_field)

    table = render_table(scores, correlation_field)

    click.echo(table)


if __name__ == "__main__":
    main()
