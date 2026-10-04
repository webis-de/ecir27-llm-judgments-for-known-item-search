

# Step 1: Create Pools

```
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec32/tot/*' --output data/pools/trec32/
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec32/tot/*' --output data/pools/trec32/ --k 50
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec32/tot/*' --output data/pools/trec32/ --k 100
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec33/tot/*' --output data/pools/trec33/
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec33/tot/*' --output data/pools/trec33/ --k 50
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec33/tot/*' --output data/pools/trec33/ --k 100
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec34/tot/*' --output data/pools/trec34/
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec34/tot/*' --output data/pools/trec34/ --k 50
./create_pool.py --runs 'data/unprocessed/trec-system-runs/results/trec34/tot/*' --output data/pools/trec34/ --k 100
```

# Step 2: Create Judgment-Batches

```
./create_judgment_batches.py --pool data/pools/trec32/top-10-pool.json --dataset trec-tot/2023
./create_judgment_batches.py --pool data/pools/trec33/top-10-pool.json --dataset trec-tot/2024/test
./create_judgment_batches.py --pool data/pools/trec34/top-10-pool.json --dataset trec-tot/2025/test
```

# Step 3: Run LLM Judgments

Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`, then run:

```
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...
export OPENAI_MODEL=openai/gpt-oss-20b

./run_llm_judgments.py data/judgment-batches/trec32/top-10-batch.json.gz --prompt bing
./run_llm_judgments.py data/judgment-batches/trec33/top-10-batch.json.gz --prompt bing
./run_llm_judgments.py data/judgment-batches/trec34/top-10-batch.json.gz --prompt bing
```

Custom Umbrela-compatible YAML prompts can be passed as a path:

```
./run_llm_judgments.py data/judgment-batches/trec32/top-10-batch.json.gz --prompt prompts/example.yaml
```

Custom prompts must define `prefix_user` with `{query}` and `{passage}`
placeholders. They may optionally use `{examples}` and define `system_message`;
see `prompts/example.yaml`.

Use `--dry-run N` to judge a deterministic random sample of `N` pairs:

```
./run_llm_judgments.py data/judgment-batches/trec32/top-10-batch.json.gz --prompt bing --dry-run 10
```

Dry-run outputs include `dry-run-N` in the filename.

The output is written beside the input and includes slugified model and prompt names
in its filename. Do not set `CACHE_DIR`; the script derives it from the input file
and model under a `.minima-cache` directory beside the input.

# Step 4: Generate Qrels

Convert the LLM judgments into a TREC-style qrels file:

```
./generate_qrels.py data/judgment-batches/trec32/top-10-batch-openai-gpt-oss-20b-bing.json.gz
```

Each raw `judgment` string is parsed into an integer relevance label (0-3) using
Umbrela's `parse_fewshot_response` (`umbrela.utils.common_utils`), which expects
the LLM response to contain a JSON-style score such as `{"O": 3}`. Judgments the
parser cannot recognize default to relevance `0` and are counted as invalid in
the summary output; note that prompts asking the model to "return only one
integer" (rather than a JSON score) are not recognized by this parser.

Output is written beside the input with a `.qrels` extension by default,
containing lines of the form `<query_id> 0 <doc_id> <relevance>`. Use
`--output` to choose a different path and `--overwrite` to replace an existing
qrels file.

# Step 5: Remove Known Items

For TREC ToT, a query's "known item" is the document judged relevant
(relevance > 0) for that query in the original TREC qrels for its year
(`data/original-qrels/`, registered as `"original"` in `qrels.jsonl`). This
step produces, for every TREC ToT year, versions of the runs and of every
non-`"original"` qrels set registered in `qrels.jsonl` with each query's known
item removed:

```
./remove_known_items.py
```

Runs are first cleaned the same way `run-trec-eval` cleans them
(deduplicating per-query documents and recomputing ranks), then each query's
known item is removed and ranks are recomputed again. Qrels files simply have
the known item's line removed per query.

Results are written to:

* `data/known-item-removed/runs-cleaned/trecXX/<run-name>.run`
* `data/known-item-removed/qrels/<qrels-name>/trecXX.qrels`

# Step 6: Run trec_eval

Register each qrels set you want evaluated in `qrels.jsonl` (mapping a qrels
name to its path per TREC ToT year), then run `trec_eval` for every run of
every year against every registered qrels set:

```
./run-trec-eval
```

TREC ToT years map to this repository's directories as trec32 = 2023,
trec33 = 2024, trec34 = 2025. The script first creates a cleaned, unzipped,
deterministic copy of every run found under
`data/unprocessed/trec-system-runs/results/trecXX/` under
`data/runs-cleaned/trecXX/`, then evaluates each cleaned run against every
qrels file listed in `qrels.jsonl` for that year.

Results are written to `data/trec-evals/<qrels-name>/trecXX/<run-name>.eval`.
Use `--trec-eval-bin` to point at a non-default `trec_eval` executable.

It also evaluates every known-item-removed run against every known-item-removed
qrels set produced by Step 5 (i.e. every combination under
`data/known-item-removed/runs-cleaned/trecXX/` and
`data/known-item-removed/qrels/<qrels-name>/trecXX.qrels`), writing results to
`data/trec-evals/known-item-removed/<qrels-name>/trecXX/<run-name>.eval`.

# Step 7: Compute Leaderboard Correlations

```
./leaderboard-correlations
```

For each TREC ToT year, this correlates every predicted leaderboard (i.e.
every non-`original` qrels set evaluated by `run-trec-eval`) against the
ground-truth leaderboard produced with the `original` qrels for that year,
using `autojudge-evaluate`'s `LeaderboardEvaluator`. It also reports
intra-judge correlations between evaluation measures and the relevance label
distribution per judge.

It also correlates every known-item-removed leaderboard (produced by
`run-trec-eval` from the runs and qrels sets under
`data/known-item-removed/`) against the same `original`-qrels truth
leaderboard, labeling these rows `known-item-removed/<qrels-name>`.

Results are written to `data/leaderboard-correlations.jsonl` and a summary is
printed to stdout. Use `--table-format` to choose the printed table format
(e.g. `github`, `latex`, `tsv`, `plain`).
