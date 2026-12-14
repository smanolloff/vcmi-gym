#!/bin/bash

function benchmark() {
  w=$1
  python -m vcmi_gym.rl.v16.es.train \
      --config data/v15/pdpspars-202610132318-config.json \
         --weights data/v15/pdpspars-202610132318-model-ppo.pt \
         --output-dir "$bench_dir/workers-$w" \
         --device cuda --seed 1 \
         --iterations 3 --directions 2 --pair-workers 1 \
         --games $w --workers $w \
         --inference-batch $w --batch-wait-ms 0 --profile-inference --eval-games 0 \
         > workers-$w.jsonl

  jq -s '
    map(select(.phase == "train")) |
    group_by(.workers_per_candidate) |
    map(
      (map(.seconds) | add) as $seconds |
      (map(.forward_calls) | add) as $calls |
      {
        workers: .[0].workers_per_candidate,
        iterations: length,
        mean_generation_seconds: ($seconds / length),
        moves_per_second: ((map(.moves) | add) / $seconds),
        mean_forward_batch_size: (
          if $calls > 0 then (map(.forward_graphs) | add) / $calls else null end
        )
      }
    )
  ' workers-*.jsonl
}

benchmark "$@"
