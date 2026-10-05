#!/usr/bin/env python3

"""Write the ranking-correlations LaTeX table from existing correlation data.

Reads data/leaderboard-correlations.jsonl (as produced by
`leaderboard-correlations`) and renders, for every judge (qrels set) found
there, a row of correlations between that judge's system ranking and the
ranking produced with the original TREC qrels, for nDCG@1000 and
Recall@1000, for TREC 32/33/34, both "with known item" (the judge's qrels
and runs as-is) and "without known item" (the `known-item-removed/<judge>`
variant produced by remove_known_items.py and evaluated by run-trec-eval).

The table has one row per (correlation coefficient, judge) pair, with the
correlation coefficient shown in the first column. Use --correlation
(repeatable) to choose which correlation coefficients to include and in
which order; see CORRELATION_DISPLAY_NAMES for the available choices. A
\\midrule is printed between the row-groups of consecutive correlation
coefficients.

This script performs no new evaluation; it only reads the already-computed
correlation data and formats it into a LaTeX table, which it prints to
stdout.
"""

import json
import math
from pathlib import Path

import click

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = REPO_ROOT / "data" / "leaderboard-correlations.jsonl"

KNOWN_ITEM_REMOVED_PREFIX = "known-item-removed/"

# Feature flags per qrels name, used to render the "Exact"/"Reminder"/"Target"
# checkmark columns. Every one of these uses the guaranteed-target-item pool
# ("-targets" qrels files); the plain-pool variants in EXCLUDED_JUDGES use
# the same judge/prompt but without that pool guarantee and are omitted
# from the tables. "bing" is a non-ToT baseline, so it has no exact/reminder/
# target variant and all three flags are False.
JUDGE_FEATURES = {
    "umbrela-bing-targets": {"prompt": "bing", "exact": False, "reminder": False, "target": False},
    "umbrela-tip-of-the-tongue-targets": {"prompt": "ToT", "exact": False, "reminder": False, "target": False},
    "umbrela-tip-of-the-tongue-targets-with-target": {"prompt": "ToT", "exact": False, "reminder": False, "target": True},
    "umbrela-tot-exact-item-targets": {"prompt": "ToT", "exact": True, "reminder": False, "target": False},
    "umbrela-tot-exact-item-targets-with-target": {"prompt": "ToT", "exact": True, "reminder": False, "target": True},
    "umbrela-tot-reminder-targets": {"prompt": "ToT", "exact": False, "reminder": True, "target": False},
    "umbrela-tot-reminder-targets-with-target": {"prompt": "ToT", "exact": False, "reminder": True, "target": True},
}

# Checkmark/crossmark symbols used for a boolean feature flag.
CHECKMARK = r"$\checkmark$"
CROSSMARK = r"$\times$"

# Correlation fields available in leaderboard-correlations.jsonl, mapped to
# the display name used in the table's caption.
CORRELATION_DISPLAY_NAMES = {
    "tauap_b": "TauAP",
    "kendall": "Kendall's $\\tau$",
    "kendall@10": "Kendall's Tau@10",
    "pearson": "Pearson",
    "spearman": "Spearman",
}
# Correlation coefficients included in the table by default, in display order.
DEFAULT_CORRELATIONS = ("tauap_b", "kendall")

# (measure field in leaderboard-correlations.jsonl, column label)
MEASURES = [("ndcg_cut_1000", "nDCG"), ("recall_1000", "Recall")]

# (TREC ToT directory name, short year label used in the table header)
TREC_YEARS = [("trec32", "32"), ("trec33", "33"), ("trec34", "34")]

TABLE_TEMPLATE = r"""\begin{table}[t]
\centering
\caption{The correlation of the system rankings between the judges and the original qrels when we leave the known item of the original qrels in the runs and qrels (with known item) and when we remove it (without known item). Judges use a prompt (Pr.) have a focus on either rewarding the exact item (E) or items that help to recall (R) and might have access to the target known item (T). We show the correlations for nDCG and Recall at~1000 and for the three ToT corpora from TREC~32, TREC~33, and TREC~34.}
\label{table-ranking-correlations}
\renewcommand{\tabcolsep}{3pt}
\begin{tabular}{@{}llllcccccccccccc@{}}

\toprule

\textbf{Corr.} & \multicolumn{3}{c}{\textbf{Judge}} & \multicolumn{6}{c}{\textbf{With Known Item}} & \multicolumn{6}{c}{\textbf{Without Known Item}} \\

\cmidrule(r){2-4} \cmidrule(lr){5-10} \cmidrule(lr){11-16}

& Pr. & F & T & \multicolumn{3}{c}{nDCG} & \multicolumn{3}{c}{Recall} & \multicolumn{3}{c}{nDCG} & \multicolumn{3}{c}{Recall} \\

\cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13} \cmidrule(l){14-16}

& & & & 32 & 33 & 34 & 32 & 33 & 34 & 32 & 33 & 34 & 32 & 33 & 34 \\

\midrule

__ROWS__

\bottomrule
\end{tabular}
\end{table}
"""


def load_correlation_rows(input_file: Path) -> list[dict]:
    """Load the rows written by leaderboard-correlations to a JSONL file."""
    rows = []
    with input_file.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def judge_display_name(judge_name: str) -> str:
    """Return the prompt label ("bing" or "ToT") for a qrels/judge name."""
    return JUDGE_FEATURES[judge_name]["prompt"]


def collect_scores(
    rows: list[dict], correlation_field: str
) -> dict[str, dict[bool, dict[str, dict[str, float]]]]:
    """Collect correlation scores as scores[judge][with_known_item][measure][trec_name]."""
    scores: dict[str, dict[bool, dict[str, dict[str, float]]]] = {}
    measure_fields = {measure for measure, _label in MEASURES}
    trec_names = {trec_name for trec_name, _year in TREC_YEARS}

    for row in rows:
        measure = row.get("truth_measure")
        trec_name = row.get("year")
        if measure not in measure_fields or trec_name not in trec_names:
            continue
        if row.get("eval_measure") != measure:
            continue
        if correlation_field not in row:
            continue

        qrels_name = row["qrels"]
        with_known_item = not qrels_name.startswith(KNOWN_ITEM_REMOVED_PREFIX)
        judge_name = (
            qrels_name
            if with_known_item
            else qrels_name[len(KNOWN_ITEM_REMOVED_PREFIX):]
        )
        if judge_name not in JUDGE_FEATURES:
            continue

        judge_scores = scores.setdefault(judge_name, {True: {}, False: {}})
        measure_scores = judge_scores[with_known_item].setdefault(measure, {})
        measure_scores[trec_name] = row[correlation_field]

    return scores


def format_score(value: float | None, is_max: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    text = f"{value:.2f}"
    if text.startswith("0."):
        text = text[1:]
    elif text.startswith("-0."):
        text = "-" + text[2:]
    if is_max:
        text = rf"\textbf{{{text}}}"
    return text


def compute_column_maxima(
    scores: dict[str, dict[bool, dict[str, dict[str, float]]]],
) -> dict[tuple[bool, str, str], float]:
    """Compute the highest value per (with_known_item, measure, trec_name) column, across judges."""
    maxima: dict[tuple[bool, str, str], float] = {}
    for judge_scores in scores.values():
        for with_known_item in (True, False):
            for measure, _label in MEASURES:
                measure_scores = judge_scores.get(with_known_item, {}).get(measure, {})
                for trec_name, value in measure_scores.items():
                    if value is None or (isinstance(value, float) and math.isnan(value)):
                        continue
                    key = (with_known_item, measure, trec_name)
                    if key not in maxima or value > maxima[key]:
                        maxima[key] = value
    return maxima


def format_judge_row(
    correlation_label: str,
    judge_name: str,
    judge_scores: dict[bool, dict[str, dict[str, float]]],
    column_maxima: dict[tuple[bool, str, str], float],
) -> str:
    """Format one table row: correlation label, judge name, then the score columns.

    The highest value per column (across judges, within this row-group) is
    printed in bold.
    """
    features = JUDGE_FEATURES[judge_name]
    if features["exact"]:
        focus = "E"
    elif features["reminder"]:
        focus = "R"
    else:
        focus = ""
    cells = [
        correlation_label,
        judge_display_name(judge_name),
        focus,
        CHECKMARK if features["target"] else CROSSMARK,
    ]
    for with_known_item in (True, False):
        for measure, _label in MEASURES:
            measure_scores = judge_scores.get(with_known_item, {}).get(measure, {})
            for trec_name, _year in TREC_YEARS:
                value = measure_scores.get(trec_name)
                max_value = column_maxima.get((with_known_item, measure, trec_name))
                is_max = (
                    value is not None
                    and not (isinstance(value, float) and math.isnan(value))
                    and max_value is not None
                    and math.isclose(value, max_value, rel_tol=1e-9, abs_tol=1e-9)
                )
                cells.append(format_score(value, is_max))

    return " & ".join(cells) + r" \\"


def render_table(
    scores_by_correlation: dict[
        str, dict[str, dict[bool, dict[str, dict[str, float]]]]
    ],
    correlation_fields: list[str],
) -> str:
    """Render the table with one row-group per correlation field, in order,

    separated by a \\midrule.
    """
    groups = []
    for correlation_field in correlation_fields:
        scores = scores_by_correlation[correlation_field]
        correlation_label = CORRELATION_DISPLAY_NAMES[correlation_field]
        column_maxima = compute_column_maxima(scores)
        group_rows = "\n\n".join(
            format_judge_row(correlation_label, judge_name, scores[judge_name], column_maxima)
            for judge_name in sorted(scores)
        )
        groups.append(group_rows)

    rows = "\n\n\\midrule\n\n".join(groups)
    return TABLE_TEMPLATE.replace("__ROWS__", rows)


@click.command()
@click.option(
    "--input",
    "input_file",
    default=DEFAULT_INPUT,
    show_default=True,
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    help="Path to the leaderboard-correlations.jsonl file to read.",
)
@click.option(
    "--correlation",
    "correlation_fields",
    multiple=True,
    default=DEFAULT_CORRELATIONS,
    show_default=True,
    type=click.Choice(sorted(CORRELATION_DISPLAY_NAMES), case_sensitive=False),
    help="Which correlation coefficient(s) to include in the table, and in which "
    "order (repeat to include several, e.g. --correlation tauap_b --correlation kendall).",
)
def main(input_file: Path, correlation_fields: tuple[str, ...]) -> None:
    rows = load_correlation_rows(input_file)

    scores_by_correlation = {}
    for correlation_field in correlation_fields:
        scores = collect_scores(rows, correlation_field)
        if not scores:
            raise click.ClickException(
                f"No matching '{correlation_field}' correlation rows found in {input_file}."
            )
        scores_by_correlation[correlation_field] = scores

    table = render_table(scores_by_correlation, list(correlation_fields))

    click.echo(table)


if __name__ == "__main__":
    main()
