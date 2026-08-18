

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

Custom prompts must define `prefix_user` with `{examples}`, `{query}`, and
`{passage}` placeholders. They may also define `system_message`; see
`prompts/example.yaml`.

The output is written beside the input and includes slugified model and prompt names
in its filename. Do not set `CACHE_DIR`; the script derives it from the input file
and model under a `.minima-cache` directory beside the input.
