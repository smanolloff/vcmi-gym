#!/bin/bash

set -euxo pipefail

TAG=false    # -t
DEL=false    # -d
FORCE=false  # -f

INIT_SECONDS=90     # cold start (40 envs, load weights, etc.)
ROLLOUT_SECONDS=45  # "ok" duration of 1 rollout (well-tuned 9950X needs 25s)
N_ROLLOUTS=5

while getopts "tdfi:r:n:" opt; do
    case "$opt" in
    t) TAG=true ;;
    d) DEL=true ;;
    f) FORCE=true ;;
    i) INIT_SECONDS=$OPTARG ;;
    r) ROLLOUT_SECONDS=$OPTARG ;;
    n) N_ROLLOUTS=$OPTARG ;;
    *) echo "Usage: $0 [-td] [-i INT] [-r INT] [-n INT]"; exit 1 ;;
    esac
done

if [ -e /workspace/.check ] && ! $FORCE; then
    echo "Already checked, nothing to do."
    exit 0
fi


function http0() {
  curl --fail-with-body -sLH "Authorization: Bearer $VAST_API_KEY" \
    --url "https://console.vast.ai/api/v1/instances/$VASTAI_INSTANCE_ID" \
    -X "$1" --json "$2"
}

function http1() {
  curl --fail-with-body -sLH "Authorization: Bearer $VAST_API_KEY" \
    --url "https://console.vast.ai/api/v1/instances/$VASTAI_INSTANCE_ID" \
    -X "$1" --json "$2"
}

SECONDS_CHECK=$((N_ROLLOUTS * ROLLOUT_SECONDS))
SECONDS_TIMEOUT=$((INIT_SECONDS + SECONDS_CHECK * 2))

CHECKPOINT=pdpyqkrb-benchmark
RUN_ID=${CHECKPOINT%-*}


function check() {
    . ~/.simorc
    cd /workspace/vcmi-gym

    # NOTE: the benchmark model should already be in the docker image
    mkdir -p data/v15
    for suffix in state-default.json model-ppo.pt optimizer-default.pt scaler-default.pt; do
        [ -f data/v15/$CHECKPOINT-$suffix ] || aws s3 cp s3://vcmi-gym/v15/models/$CHECKPOINT-$suffix data/v15/
    done

    link_checkpoint -y $CHECKPOINT $RUN_ID data/v15/

    # timeout returns:
    #   0   command finished
    #   124 command timed out
    #   other = command failed
    command="python -m vcmi_gym.rl.v15.ppo_gnn --dry-run --max-rollouts $N_ROLLOUTS --skip-eval -f data/v15/$CHECKPOINT-config.json --seed=1"
    date
    # Temporary disable -e to capture non-0 exit statuses without aborting
    set +e
    output=$(timeout --foreground $SECONDS_TIMEOUT $command)
    status=$?
    set -e
    date

    if [ $status -eq 124 ]; then
        echo "CHECK FAILED (timeout)"
        return $status
    elif [ $status -ne 0 ]; then
        echo "CHECK FAILED (error)"
        return $status
    fi

    line=$(printf "%s" "$output" | grep '"event": "finish"') || :
    t=$(printf "%s" "$line" | jq -e "((.message.timers.all * 100 / 5) | round) / 100")

    # -le works for integers only
    if [ "${t%.*}" -le $ROLLOUT_SECONDS ]; then
        echo "CHECK PASSED: t=$t (max=$ROLLOUT_SECONDS)"
        $TAG && tmux rename-window $VASTAI_INSTANCE_ID:PASSED || :
        $TAG && http0 PUT '{"label": "PASSED"}' || :
        echo 1 > /workspace/.check
    else
        echo "CHECK FAILED: t=$t (max=$ROLLOUT_SECONDS)"
        $TAG && tmux rename-window $VASTAI_INSTANCE_ID:FAILED || :
        $TAG && http0 PUT '{"label": "FAILED"}' || :
        $DEL && http0 DELETE '{}' || :
        echo 0 > /workspace/.check
    fi
}

$TAG && http0 PUT '{"label": "check..."}' || :

# Return is 0 if passed or failed, non-0 if errored
check
