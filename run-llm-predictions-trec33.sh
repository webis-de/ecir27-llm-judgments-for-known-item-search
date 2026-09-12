#!/usr/bin/env bash
set -eo pipefail

JOB_ID="${1:-$(squeue --me --states=R --noheader --format="%i" | head -n 1)}"

if [ -z "$JOB_ID" ]; then
    echo "Error: No running Slurm job found for your user."
    exit 1
fi

echo "Connecting to Job ID: $JOB_ID"

srun --jobid="$JOB_ID" --overlap bash << 'EOF'

source .venv/bin/activate

export OPENAI_API_KEY='<API_KEY>'
export OPENAI_BASE_URL='http://localhost:8001/v1'
export OPENAI_MODEL='openai/gpt-oss-20b'

BATCH_FILE="data/judgment-batches/trec33/top-10-batch-with-targets.json.gz"
PROMPTS=("bing" "prompts/tot-exact-item.yaml" "prompts/tot-reminder.yaml" "prompts/tip-of-the-tongue.yaml" "prompts/tot-exact-item-with-target.yaml" "prompts/tot-reminder-with-target.yaml" "prompts/tip-of-the-tongue-with-target.yaml")

for prompt in "${PROMPTS[@]}"; do
    echo "=========================================="
    echo "Processing prompt: $prompt"
    echo "=========================================="
    
    for run in {1..3}; do
        echo "--> Run $run of 3 for prompt: $prompt"
        ./run_llm_judgments.py "$BATCH_FILE" --prompt "${prompt}" --overwrite
    done
done

echo "All runs finished."
EOF
