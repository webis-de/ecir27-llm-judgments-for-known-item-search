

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
