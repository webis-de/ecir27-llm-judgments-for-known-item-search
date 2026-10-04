#!/usr/bin/env python3

"""Plot correlations between evaluation measures, per TREC ToT track.

For every judge (qrels set) we have evaluations for -- i.e. every
subdirectory of data/trec-evals/, including "original" (the ground-truth
qrels) -- and for each TREC ToT year (trec32 = 2023, trec33 = 2024,
trec34 = 2025), this reads that judge's trec_eval leaderboard from
data/trec-evals/<judge>/trecXX/ and computes the correlation between the
system rankings induced by every pair of evaluation measures available
there, for every correlation coefficient in CORRELATIONS (TauAP and
Kendall's Tau by default).

The measures considered are the ones run-trec-eval actually computes:

* recip_rank (MRR): rank of the single known item, the measure most
  directly tied to the "tip-of-the-tongue" / known-item-search task.
* ndcg_cut_10 (nDCG@10) and ndcg_cut_1000 (nDCG@1000): graded, rank-
  sensitive measures at an early and a deep cutoff.
* recall_1000 (Recall@1000): whether the known item was retrieved at all
  within a deep cutoff.

Together these span early-precision-oriented measures (MRR, nDCG@10),
deep-recall-oriented measures (Recall@1000), and a measure in between
(nDCG@1000), which makes them a sensible, non-redundant selection for
comparing how differently measures rank the same runs.

For each judge and each correlation coefficient, the three per-track
correlation matrices are rendered as Seaborn heatmaps in a single figure
(one subplot per track) and written to their own PDF file, named after the
judge and the correlation coefficient, in an output directory.

This script performs no new evaluation beyond the measure-correlation
computation itself; it reads the already-computed trec_eval leaderboards
from data/trec-evals/.
"""

import io
from contextlib import redirect_stdout
from pathlib import Path

import click
import matplotlib

matplotlib.use("pdf")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from autojudge_evaluate.evaluation import LeaderboardEvaluator

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_EVALS_ROOT = REPO_ROOT / "data" / "trec-evals"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "plots" / "measure-correlations"

# Subdirectories of data/trec-evals/ that are not themselves a judge's
# leaderboard (known-item-removed instead nests one subdirectory per judge).
NON_JUDGE_DIRS = {"known-item-removed"}

# (TREC ToT directory name, short label used as the subplot title)
TREC_YEARS = [("trec32", "TREC 32"), ("trec33", "TREC 33"), ("trec34", "TREC 34")]

# Evaluation measures to compare, in display order, mapped to their
# trec_eval field name (see run-trec-eval's MEASURES) and a display label.
MEASURES = [
    ("recip_rank", "MRR"),
    ("ndcg_cut_10", "nDCG@10"),
    ("ndcg_cut_1000", "nDCG@1000"),
    ("recall_1000", "Recall@1000"),
]

# Correlation coefficients to plot: field name in autojudge-evaluate's output,
# mapped to (display name used in the plot title, filename suffix).
CORRELATIONS = [
    ("tauap_b", "TauAP", "tauap"),
    ("kendall", "Kendall's Tau", "kendall"),
]


def judges_in(evals_root: Path) -> list[str]:
    """List every judge (qrels set) name with a leaderboard under evals_root."""
    return sorted(
        path.name
        for path in evals_root.iterdir()
        if path.is_dir() and path.name not in NON_JUDGE_DIRS
    )


def compute_measure_correlation_matrices(
    eval_dir: Path, correlation_fields: list[str]
) -> dict[str, pd.DataFrame]:
    """Compute the correlation matrices between MEASURES for one track.

    Returns a dict mapping each correlation field to its measure x measure
    correlation matrix.
    """
    measure_fields = [field for field, _label in MEASURES]
    evaluator = LeaderboardEvaluator(
        truth_leaderboard=eval_dir,
        truth_format="trec_eval",
        eval_format="trec_eval",
        correlation_methods=correlation_fields,
        on_missing="warn",
    )
    with redirect_stdout(io.StringIO()):
        correlations = evaluator.evaluate(eval_dir)

    labels = [label for _field, label in MEASURES]
    matrices = {
        correlation_field: pd.DataFrame(index=labels, columns=labels, dtype=float)
        for correlation_field in correlation_fields
    }
    for (truth_measure, eval_measure), values in correlations.items():
        if truth_measure not in measure_fields or eval_measure not in measure_fields:
            continue
        truth_label = dict(MEASURES)[truth_measure]
        eval_label = dict(MEASURES)[eval_measure]
        for correlation_field in correlation_fields:
            matrices[correlation_field].loc[truth_label, eval_label] = values[correlation_field]

    return matrices


def render_plot(
    judge_name: str, correlation_name: str, matrices: dict[str, pd.DataFrame]
) -> plt.Figure:
    """Render one correlation heatmap per track, side by side in a single figure."""
    sns.set_theme(style="white")
    n = len(matrices)
    # Give the colorbar its own narrow gridspec column instead of letting
    # seaborn carve it out of the last heatmap's slot, so all heatmaps stay
    # the same (square) size and the heatmaps can sit right next to each
    # other with (almost) no gap.
    fig = plt.figure(figsize=(3.3 * n + 0.4, 4.1))
    gridspec = fig.add_gridspec(
        1,
        n + 1,
        width_ratios=[1] * n + [0.05],
        wspace=0.003,
        left=0.09,
        right=0.93,
        top=0.86,
        bottom=0.28,
    )
    axes = [fig.add_subplot(gridspec[0, index]) for index in range(n)]
    cbar_ax = fig.add_subplot(gridspec[0, n])

    for index, (ax, (track_label, matrix)) in enumerate(zip(axes, matrices.items())):
        # Only the leftmost heatmap needs y-axis (measure) labels, since the
        # boxes sit right next to each other and the colorbar already serves
        # as the shared legend for the other two.
        is_first = index == 0
        is_last = index == n - 1
        sns.heatmap(
            matrix.astype(float),
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            cbar=is_last,
            cbar_ax=cbar_ax if is_last else None,
            square=True,
            yticklabels=is_first,
        )
        ax.set_title(track_label)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        if is_first:
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    fig.suptitle(f"{correlation_name} correlation between evaluation measures ({judge_name})")
    return fig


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
    "--output-dir",
    default=DEFAULT_OUTPUT_DIR,
    show_default=True,
    type=click.Path(path_type=Path, file_okay=False),
    help="Directory to write one <judge>-<correlation>.pdf plot per judge and "
    "correlation coefficient to (existing files are overwritten).",
)
def main(evals_root: Path, output_dir: Path) -> None:
    judge_names = judges_in(evals_root)
    if not judge_names:
        raise click.ClickException(f"No judge leaderboards found under {evals_root}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    correlation_fields = [field for field, _name, _suffix in CORRELATIONS]

    for judge_name in judge_names:
        matrices_by_correlation = {field: {} for field in correlation_fields}
        for trec_name, track_label in TREC_YEARS:
            eval_dir = evals_root / judge_name / trec_name
            if not eval_dir.is_dir():
                raise click.ClickException(f"Missing eval directory: {eval_dir}")
            track_matrices = compute_measure_correlation_matrices(eval_dir, correlation_fields)
            for field in correlation_fields:
                matrices_by_correlation[field][track_label] = track_matrices[field]

        for correlation_field, correlation_name, suffix in CORRELATIONS:
            output_file = output_dir / f"{judge_name}-{suffix}.pdf"
            fig = render_plot(judge_name, correlation_name, matrices_by_correlation[correlation_field])
            fig.savefig(output_file, format="pdf")
            plt.close(fig)

            click.echo(
                f"Wrote {correlation_name} measure-correlations plot for judge "
                f"'{judge_name}' to {output_file}."
            )


if __name__ == "__main__":
    main()

