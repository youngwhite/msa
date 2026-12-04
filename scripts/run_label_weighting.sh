#!/usr/bin/env bash
# The label-weighting 4x3 factorial, plus contrastive MMIM on the same seeds.
#
#   bash scripts/run_label_weighting.sh            # every arm not yet complete
#   JOBS=3 bash scripts/run_label_weighting.sh     # seeds per arm in parallel (default 2)
#
# The design and its criterion are in docs/decisions.md (2026-09-15, with the
# 2026-12-04 addendum, both fixed before any arm ran). The arms' arguments live in
# reproduce_all.sh (groups lw_*), and this script only orders and resumes them.
# The control and the contrastive arm go first, so a run cut short still holds
# the two lines every other arm is compared with.
#
# Resumable: an arm with all 20 seeds on disk is skipped. Each seed is one train.py
# subprocess (train_parallel.py), so the CUDA memory cap has to travel by
# environment. On a shared unified-memory machine (GB10), set
#   PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.15
# before starting. An unbounded caching allocator there can OOM other people's jobs.
#
# Do not edit code while this runs (convention 3): every arm records the commit and
# whether the tree was dirty, and a dirty arm has to be rerun.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
JOBS=${JOBS:-2}
N_SEEDS=20

ARMS=(lw_uniform_l1 lw_contrast_on)
for g in $(bash scripts/reproduce_all.sh --list | grep '^lw_'); do
    case " ${ARMS[*]} " in *" $g "*) ;; *) ARMS+=("$g") ;; esac
done

FAILED=()
for g in "${ARMS[@]}"; do
    done_seeds=$(find "outputs/$g" -name result.json 2>/dev/null | wc -l)
    if [ "$done_seeds" -ge "$N_SEEDS" ]; then
        echo "== $g: $done_seeds seeds on disk, skipping"
        continue
    fi
    echo "== $g ($(date '+%F %T'))"
    # shellcheck disable=SC2046
    if ! $PY scripts/train_parallel.py --jobs "$JOBS" --run-group "$g" \
            $(bash scripts/reproduce_all.sh --args "$g"); then
        FAILED+=("$g")
    fi
done

if [ ${#FAILED[@]} -ne 0 ]; then
    echo "failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "all arms complete ($(date '+%F %T')). Next: .venv/bin/python scripts/label_weighting_report.py"
