import glob
from collections import defaultdict
from dataclasses import dataclass, field

PATH = 'data/judgment-batches/*/*.qrels'
MODELS = ["openai-gpt-oss-20b"]
PREFIX = "top-10-batch-with-targets"


@dataclass
class QrelStats:
    queries: set = field(default_factory=set)
    docs: set = field(default_factory=set)
    total_judgments: int = 0
    rel_0_judgments: int = 0
    rel_1_judgments: int = 0
    rel_2_judgments: int = 0
    rel_3_judgments: int = 0

    def add(self, query_id: str, doc_id: str, relevance: int):
        self.queries.add(query_id)
        self.docs.add(doc_id)
        self.total_judgments += 1

        if relevance == 0:
            self.rel_0_judgments += 1
        elif relevance == 1:
            self.rel_1_judgments += 1
        elif relevance == 2:
            self.rel_2_judgments += 1
        elif relevance >= 3:
            self.rel_3_judgments += 1

    @property
    def total_rel_judgments(self) -> int:
        return self.rel_1_judgments + self.rel_2_judgments + self.rel_3_judgments

    @property
    def num_queries(self) -> int:
        return len(self.queries)

    @property
    def num_docs(self) -> int:
        return len(self.docs)

    @property
    def avg_rel_per_query(self) -> float:
        return self.total_rel_judgments / self.num_queries if self.num_queries > 0 else 0.0

    @property
    def avg_judg_per_query(self) -> float:
        return self.total_judgments / self.num_queries if self.num_queries > 0 else 0.0


def escape_latex(text: str) -> str:
    return text.replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')


def parse_dataset_and_prompt(filename: str) -> tuple[str, str, str] | None:
    if PREFIX not in filename:
        return None
    parts = filename.split('/')
    dataset = parts[-2]
    clean_name = parts[-1].removesuffix(".qrels").replace(PREFIX, "")
    for model in MODELS:
        marker = f"-{model}-"
        if marker in clean_name:
            prompt_name = clean_name.replace(marker, "").strip("-")
            return dataset, model, prompt_name
    return None


def parse_judgment_record(line: str) -> tuple[str, str, int]:
    query_id, _, doc_id, relevance = line.strip().split()
    return query_id, doc_id, int(relevance)


def generate_latex_table(stats_dict: dict) -> str:
    dataset_groups = defaultdict(list)
    for (dataset, model, prompt_name), stats in sorted(stats_dict.items()):
        dataset_groups[dataset].append((prompt_name, stats))

    latex = []
    latex.append(r"\begin{table}[htbp]")
    latex.append(r"\centering")
    latex.append(r"\caption{Übersicht und Statistiken der Qrels-Datensätze}")
    latex.append(r"\label{tab:qrels-stats}")
    latex.append(r"\begin{tabular}{llrrrrrrrr}")
    latex.append(r"\toprule")
    latex.append(
        r"\textbf{Dataset} & \textbf{Prompt} & \textbf{\# Q} & \textbf{\# Judg} & "
        r"\textbf{Rel 0} & \textbf{Rel 1} & \textbf{Rel 2} & \textbf{Rel 3} & "
        r"\textbf{Avg Judg/Q} & \textbf{Avg Rel/Q} \\"
    )
    latex.append(r"\midrule")

    ds_keys = list(dataset_groups.keys())
    for ds_idx, dataset in enumerate(ds_keys):
        prompts = dataset_groups[dataset]
        num_prompts = len(prompts)
        ds_clean = escape_latex(dataset)

        for p_idx, (prompt_name, stats) in enumerate(prompts):
            prompt_clean = escape_latex(prompt_name)

            if p_idx == 0:
                ds_col = f"\\multirow{{{num_prompts}}}{{*}}{{{ds_clean}}}"
            else:
                ds_col = ""

            row = (
                f"{ds_col} & {prompt_clean} & "
                f"{stats.num_queries} & "
                f"{stats.total_judgments} & "
                f"{stats.rel_0_judgments} & "
                f"{stats.rel_1_judgments} & "
                f"{stats.rel_2_judgments} & "
                f"{stats.rel_3_judgments} & "
                f"{stats.avg_judg_per_query:.2f} & "
                f"{stats.avg_rel_per_query:.2f} \\\\"
            )
            latex.append(row)

        if ds_idx < len(ds_keys) - 1:
            latex.append(r"\midrule")

    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    return "\n".join(latex)


def generate_latex_table_grouped_by_prompt(stats_dict: dict) -> str:
    prompt_groups = defaultdict(list)
    for (dataset, model, prompt_name), stats in sorted(stats_dict.items()):
        prompt_groups[prompt_name].append((dataset, stats))

    latex = []
    latex.append(r"\begin{table}[htbp]")
    latex.append(r"\centering")
    latex.append(r"\caption{Vergleich der Prompts über alle Datensätze}")
    latex.append(r"\label{tab:qrels-prompts}")
    latex.append(r"\begin{tabular}{llrrrrrrrr}")
    latex.append(r"\toprule")
    latex.append(
        r"\textbf{Prompt} & \textbf{Dataset} & \textbf{\# Q} & \textbf{\# Judg} & "
        r"\textbf{Rel 0} & \textbf{Rel 1} & \textbf{Rel 2} & \textbf{Rel 3} & "
        r"\textbf{Avg Judg/Q} & \textbf{Avg Rel/Q} \\"
    )
    latex.append(r"\midrule")

    prompt_keys = list(prompt_groups.keys())
    for p_idx, prompt_name in enumerate(prompt_keys):
        datasets = prompt_groups[prompt_name]
        num_ds = len(datasets)
        prompt_clean = escape_latex(prompt_name)

        for d_idx, (dataset, stats) in enumerate(datasets):
            ds_clean = escape_latex(dataset)

            prompt_col = f"\\multirow{{{num_ds}}}{{*}}{{{prompt_clean}}}" if d_idx == 0 else ""

            row = (
                f"{prompt_col} & {ds_clean} & "
                f"{stats.num_queries} & "
                f"{stats.total_judgments} & "
                f"{stats.rel_0_judgments} & "
                f"{stats.rel_1_judgments} & "
                f"{stats.rel_2_judgments} & "
                f"{stats.rel_3_judgments} & "
                f"{stats.avg_judg_per_query:.2f} & "
                f"{stats.avg_rel_per_query:.2f} \\\\"
            )
            latex.append(row)

        if p_idx < len(prompt_keys) - 1:
            latex.append(r"\midrule")

    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    return "\n".join(latex)


def generate_latex_pivot_table(stats_dict: dict) -> str:
    datasets = sorted(list({ds for ds, _, _ in stats_dict.keys()}))
    prompts = sorted(list({p for _, _, p in stats_dict.keys()}))

    lookup = {(p, ds): stats for (ds, m, p), stats in stats_dict.items()}

    latex = []
    latex.append(r"\begin{table}[htbp]")
    latex.append(r"\centering")
    latex.append(r"\caption{Prompt-Statistiken im direkten Dataset-Vergleich}")
    latex.append(r"\label{tab:qrels-pivot}")

    col_spec = "l" + "rrr" * len(datasets)
    latex.append(f"\\begin{{tabular}}{{{col_spec}}}")
    latex.append(r"\toprule")

    ds_headers = [f"\\multicolumn{{3}}{{c}}{{\\textbf{{{escape_latex(ds)}}}}}" for ds in datasets]
    latex.append(r"\textbf{Prompt} & " + " & ".join(ds_headers) + r" \\")

    cmidrules = []
    for i in range(len(datasets)):
        start = 2 + i * 3
        end = start + 2
        cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")
    latex.append(" ".join(cmidrules))

    sub_headers = [r"\textbf{\# Judg}", r"\textbf{\# Rel}", r"\textbf{Avg Rel/Q}"] * len(datasets)
    latex.append("& " + " & ".join(sub_headers) + r" \\")
    latex.append(r"\midrule")

    for prompt_name in prompts:
        row_cells = [escape_latex(prompt_name)]
        for ds in datasets:
            stats = lookup.get((prompt_name, ds))
            if stats:
                row_cells.extend([
                    str(stats.total_judgments),
                    str(stats.total_rel_judgments),
                    f"{stats.avg_rel_per_query:.2f}"
                ])
            else:
                row_cells.extend(["-", "-", "-"])
        latex.append(" & ".join(row_cells) + r" \\")

    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    return "\n".join(latex)


def main():
    stats_dict = defaultdict(QrelStats)

    for file in glob.glob(PATH):
        parsed = parse_dataset_and_prompt(file)
        if parsed is None:
            continue

        dataset, model, prompt_name = parsed
        key = (dataset, model, prompt_name)
        print(f"File: {file} -> Key: {key}")

        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                query_id, doc_id, relevance = parse_judgment_record(line)
                stats_dict[key].add(query_id, doc_id, relevance)

    latex_table = generate_latex_pivot_table(stats_dict)

    print(latex_table)

    # with open("qrels_stats.tex", "w", encoding="utf-8") as f:
        # f.write(latex_table)


if __name__ == '__main__':
    main()