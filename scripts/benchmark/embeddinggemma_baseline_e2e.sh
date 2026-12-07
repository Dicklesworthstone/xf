#!/usr/bin/env bash
# Benchmark EmbeddingGemma on the archive retrieval corpus at five batch sizes.
set -euo pipefail

model=embeddinggemma-300m
corpus=${CORPUS_FILE:-tests/fixtures/benchmark_corpus.json}
results_dir=${RESULTS_DIR:-/tmp/embeddinggemma_baseline}
warmup=${WARMUP_ITERS:-10}
measure=${MEASURE_ITERS:-100}
log=/tmp/embeddinggemma_baseline_e2e.log

if [[ ! "$measure" =~ ^0*[1-9][0-9]*$ ]]; then
    echo "MEASURE_ITERS must be a positive integer." >&2
    exit 1
fi

if [[ ! -r "$corpus" ]]; then
    echo "Cannot read benchmark corpus: $corpus" >&2
    exit 1
fi

run_xf() {
    cargo run --release --quiet -- "$@"
}

model_info=$(run_xf --format json models info "$model")
if ! jq -e '.available == true' <<<"$model_info" >/dev/null; then
    echo "This xf build cannot load $model." >&2
    exit 1
fi
if jq -e '.downloaded == true' <<<"$model_info" >/dev/null; then
    echo "Benchmarking $model from the local cache." | tee "$log"
else
    echo "The benchmark will download $model on first use." | tee "$log"
fi

mkdir -p "$results_dir"
run_dir=$(mktemp -d "$results_dir/.embeddinggemma.XXXXXX")
trap 'rm -rf -- "$run_dir"' EXIT
batch_reports=()
for batch in 1 8 16 32 64; do
    batch_dir="$run_dir/batch_$batch"
    echo "Batch size $batch" | tee -a "$log"
    run_xf benchmark --model "$model" --corpus "$corpus" \
        --warmup-iters "$warmup" --measure-iters "$measure" \
        --batch-size "$batch" --output-dir "$batch_dir" 2>&1 | tee -a "$log"

    # xf emits benchmark_<model>_<timestamp>.json alongside CSV and Markdown.
    reports=("$batch_dir"/benchmark_*.json)
    if [[ ${#reports[@]} != 1 || ! -f "${reports[0]}" ]]; then
        echo "Expected one JSON report for batch size $batch" >&2
        exit 1
    fi
    if ! jq -e --arg model "$model" --argjson batch "$batch" \
        '.metadata.model == $model and .metadata.batch_size == $batch
         and (.metadata.measure_iters | type == "number" and . > 0)
         and (.latency_ms | type == "array" and length > 0 and all(.[]; type == "number"))
         and .speed != null and .quality != null' "${reports[0]}" >/dev/null; then
        echo "Invalid benchmark metadata or missing measurements for $model, batch size $batch" >&2
        exit 1
    fi
    mv -- "${reports[0]}" "$run_dir/batch_${batch}.json"
    batch_reports+=("$run_dir/batch_${batch}.json")
done

summary=embeddinggemma_300m_baseline.json
jq -s --arg model "$model" --arg timestamp "$(date -u +%FT%TZ)" \
    --arg git_sha "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    --argjson model_details "$model_info" \
    '{model: $model, type: "benchmark", timestamp: $timestamp, git_sha: $git_sha,
      model_details: $model_details, batch_results: .}' \
    "${batch_reports[@]}" > "$run_dir/$summary"
for report in "${batch_reports[@]}"; do
    mv -- "$report" "$results_dir/"
done
mv -- "$run_dir/$summary" "$results_dir/$summary"
echo "Baseline report written to $results_dir/$summary" | tee -a "$log"
