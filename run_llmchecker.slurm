#!/bin/bash
# ---------------------------------------------------------------------------
# OWASP Benchmark (Java) direct-prompting SAST run with gpt-oss-120b on UAHPC.
#
# Starts llama-server (from the llama_cuda.sif Apptainer image) on the
# allocated A100-80GB, waits for the model to load, then runs llmchecker.py
# against it. Results are resumable: if the job hits its time limit, just
# submit it again with the same RUN number.
#
# Usage (from the directory holding llmchecker.py):
#   sbatch run_llmchecker.slurm                          # full benchmark, run 1
#   sbatch run_llmchecker.slurm --per-category 20        # extra args go to llmchecker.py
#   sbatch --array=1-3 run_llmchecker.slurm              # 3 repeat runs (run1..run3)
#   RUN=2 sbatch run_llmchecker.slurm --constrain        # pick run number by hand
#   MODEL=/scratch/$USER/other.gguf sbatch run_llmchecker.slurm
# ---------------------------------------------------------------------------
#SBATCH --job-name=owasp-gptoss
#SBATCH --partition=gpu
#SBATCH --qos=gpu
# Ask for the 80 GB A100 by GRES type (as shown by sinfo: gpu:a100-80:1) so
# SLURM can't hand us a 16 GB card. To pin one node instead, comment this out
# and use e.g.  #SBATCH --gpus=1  +  #SBATCH --nodelist=uahpc-gpu003
# (a nodelist range like uahpc-gpu[003-005] would request ALL three nodes).
#SBATCH --gres=gpu:a100-80:1
#SBATCH --cpus-per-task=8
# Model is ~65 GB and mmap'd from /scratch; leave host RAM headroom.
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

# ----- configuration (override any of these with VAR=value sbatch ...) -----
SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$PWD}
SIF=${SIF:-$HOME/gpt-oss/llama_cuda.sif}                    # built from llama_cuda.def
MODEL=${MODEL:-/scratch/$USER/gpt-oss-120b-F16.gguf}
MODEL_NAME=${MODEL_NAME:-$(basename "$MODEL" .gguf)}
BENCHMARK=${BENCHMARK:-/scratch/$USER/BenchmarkJava}        # git clone of OWASP-Benchmark/BenchmarkJava
SCRIPT=${SCRIPT:-$SUBMIT_DIR/llmchecker.py}
# Keep results in home, NOT /scratch: scratch is wiped about every 3 weeks.
OUTDIR=${OUTDIR:-$SUBMIT_DIR/llm-results/$MODEL_NAME}
RUN=${SLURM_ARRAY_TASK_ID:-${RUN:-1}}
PARALLEL=${PARALLEL:-4}            # llama-server slots == concurrent requests
CTX_PER_SLOT=${CTX_PER_SLOT:-8192} # same per-request context as the Ollama version
MIN_VRAM_MIB=${MIN_VRAM_MIB:-75000}
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))   # avoid clashes with other jobs on the node
THREADS=${SLURM_CPUS_PER_TASK:-8}
SERVER_LOG=$SUBMIT_DIR/llama-server-${SLURM_JOB_ID:-local}.log

echo "== $(date)  job ${SLURM_JOB_ID:-?} on $(hostname)  run=$RUN"
module load apptainer

# ----- pre-flight checks -----
for f in "$SIF" "$MODEL" "$SCRIPT" "$BENCHMARK/expectedresults-1.2.csv"; do
    [[ -e "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
if (( VRAM < MIN_VRAM_MIB )); then
    echo "ERROR: GPU has ${VRAM} MiB VRAM; gpt-oss-120b needs ~80 GB. Request an A100-80." >&2
    exit 1
fi

# ----- start llama-server in the background -----
APPT=(apptainer exec --nv -B /scratch:/scratch "$SIF")

"${APPT[@]}" llama-server \
    -m "$MODEL" \
    --alias "$MODEL_NAME" \
    -ngl 999 \
    -c $((PARALLEL * CTX_PER_SLOT)) \
    --parallel "$PARALLEL" \
    --jinja \
    -t "$THREADS" \
    --host 127.0.0.1 --port "$PORT" \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'echo "stopping llama-server"; kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true' EXIT

echo "llama-server pid $SERVER_PID on port $PORT (log: $SERVER_LOG); loading model..."
for i in $(seq 1 120); do          # up to 30 min: loading 65 GB from /scratch can be slow
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: llama-server exited during load; last log lines:" >&2
        tail -n 40 "$SERVER_LOG" >&2
        exit 1
    fi
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
        echo "server ready after ~$((i * 15))s"
        break
    fi
    sleep 15
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "ERROR: server never became healthy" >&2; exit 1; }
nvidia-smi --query-gpu=memory.used --format=csv

# ----- run the benchmark (python3 from the container; script is stdlib-only) -----
set +e
"${APPT[@]}" python3 "$SCRIPT" \
    --benchmark "$BENCHMARK" \
    --host "http://127.0.0.1:$PORT" \
    --model "$MODEL_NAME" \
    --run "$RUN" \
    --outdir "$OUTDIR" \
    --workers "$PARALLEL" \
    "$@"
STATUS=$?
set -e

echo "== $(date)  llmchecker exit status $STATUS"
[[ $STATUS -eq 2 ]] && echo "Some tests are unanswered; resubmit with RUN=$RUN to finish them."
exit $STATUS
