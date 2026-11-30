# v16 Gumbel AlphaZero

## Train with two-sided self-play

Run from the repository root with a v16 connector and VCMI build that support `BattleSession`. Use `VCMIGYM_DEBUG=1` if only the debug connector has `connect_battle`.

```sh
VCMIGYM_DEBUG=1 python -m vcmi_gym.rl.v16.gaz.train \
  --config data/v15/pdpspars-202610132318-config.json \
  --weights data/v15/pdpspars-202610132318-model-ppo.pt \
  --output-dir data/v16/gaz \
  --iterations 10 --games 8 --workers 4 \
  --simulations 16 --root-actions 8 --depth 8 --eval-games 4
```

Use `--device cuda` on a CUDA machine. Omit `--iterations` to train until stopped, or pass a positive count to run that many additional iterations (also after `--resume`). Stop with Ctrl-C and resume from the last completed local checkpoint; in-progress self-play is not saved. Omit `--weights` to initialize randomly. GAZ uses one GNN for both policy and value. It accepts bare GNN state dicts and compatible checkpoints with a `model.` prefix. `--env-index` selects the `train.env_metas` entry for battle generation. For a short pipeline check, try `--iterations 1 --games 2 --workers 2 --simulations 4 --root-actions 2 --depth 3 --max-moves 5 --updates 2`. Leave `--max-moves` unset for training unless you want to score unusually long games at an earlier cutoff.

- **Search:** A worker saves the root and expanded positions below the depth cap. Search walks cached edges in Python and restores the parent checkpoint to simulate only a new edge. Terminal and depth-capped values are reused; the worker restores the root before committing the selected move. The root uses Gumbel sampling and successive halving; interior traversal allocates visits toward the improved policy. Workers send the first wave of playable root children in one inference request; later simulations are sequential. Use `--no-root-batching` for a one-graph-per-request baseline without changing the search budget. Targets are completed-Q policy weights over **all** legal actions in the root graph, not visit counts. Checkpoints restore RNG, so the tree models each path deterministically; it does not sample chance nodes. Snapshots are scoped to one real move. Use `--root-only-checkpointing` to keep only the root snapshot and replay known moves when expanding a deeper edge. It trades fewer snapshots for more simulator steps without changing the simulation budget or depth limit.
- **Workers:** Each self-play worker boots VCMI once and resets the battle between games, including across iterations. Pending games go to the next worker that finishes, so use `--games` greater than `--workers` to keep a queue (e.g. `--games 48 --workers 24`). With one game per worker there is nothing to dispatch after a game finishes. The learner still waits for the entire batch, and battle seeds come from per-worker RNG streams, so assignment timing can change which battles are played. Set the environment's `user_timeout` high enough for learner updates and any arena games. By default, arena workers start only when evaluation is due, and each side/mode pool shuts down before the next starts. Use `--persistent-eval-workers` to start all training arena pools up front and reuse them if the machine can hold them alongside self-play. Persistent workers advance their RNG streams across evaluations instead of restarting from the same seeds. Both arena timeouts are set to `600 + --eval-interval` seconds, rounding fractional intervals up.
- **Progress:** Startup prints the resolved GAZ options, including the effective learning rate and config path, to stderr. Phase changes and periodic updates go to stderr; per-iteration JSON metrics go to stdout. Self-play reports completed games and graphs evaluated, and the learner reports completed optimizer updates. Use `--progress-interval 5` for more frequent updates (default: 10 seconds), or `--progress-interval 0` to turn them off.
- **Training:** Both sides play with the same frozen checkpoint during collection. Samples store the root graph (including local action IDs), search policy, and final army-value efficiency from the acting side's perspective. The only value target is `(enemy value lost - own value lost) / total starting army value`, bounded to `[-1, 1]`. Search uses the same score at battle end or at a round/move cutoff; cutoffs still count as draws in result metrics. A costly win can score below zero. The learner uses ragged policy cross-entropy and MSE on the `tanh`-bounded value output. Warm-starting from PPO reuses weights, not PPO's shaped-return objective.
- **Checkpoints:** `latest.pt` is a bare GNN state dict. `trainer.pt` also contains the optimizer, learner RNG, and completed iteration. Pass `--resume data/v16/gaz/trainer.pt` to continue; replay is refilled rather than loaded. Resuming keeps the saved learning rate unless `--lr-reset` is passed. New runs default to `3e-4`. Worker RNG state is not saved, so resuming does not reproduce the battle or search RNG streams of an uninterrupted run. If using a neural arena opponent, pass the same `--eval-baseline-weights` after resuming.
- **Evaluation:** `--eval-games` plays a side-balanced set per selected mode against **BattleAI**. Use `--eval-mode greedy` to skip search, `--eval-mode search` to skip greedy, or `--eval-mode compare` (default) to run both. Pass `--eval-baseline-weights PATH` to use a frozen greedy neural opponent instead, e.g. the original PPO checkpoint. Arena search disables Gumbel noise. Against BattleAI, depth counts candidate decisions because VCMI plays BattleAI's replies between them. With `--eval-games 12 --eval-interval 3600`, evaluation runs after the first iteration, the final iteration of a bounded run, and any completed iteration where at least an hour has elapsed since the last evaluation finished. The interval defaults to `0` (evaluate every iteration); `--eval-games 0` disables evaluation regardless of the interval. The JSON names the opponent in `arena_opponent` and reports win rate and `mean_efficiency` for each mode. Self-play uses side 0's perspective (`wins` and `losses` mean side 0 and side 1 wins); both arena modes use the candidate's perspective. The separate `vcmi_gym.tools.arena` CLI also prints mean terminal army efficiency alongside win rate against opponents such as BattleAI.

## Learning rate schedule

For a randomly initialized model, omit `--weights` and optionally add `--learning-rate 0.001 --lr-final 0.0001 --lr-decay-iterations 20`. This uses the initial rate for all learner updates in the first iteration, decays linearly to the final rate in iteration 20, and holds it there thereafter. The actual rate for each iteration appears as `learner.learning_rate` in JSON and `learner/learning_rate` in W&B.

`trainer.pt` saves the schedule. On resume, the checkpoint's schedule (or constant rate) is kept unless you pass `--lr-reset`. Use `--lr-reset --learning-rate 0.0003` for a new constant rate, or also pass `--lr-final` and `--lr-decay-iterations` to start a new decay schedule at the next iteration. The rest of the optimizer state is preserved.

## W&B, S3, and dry runs

Local training does not contact W&B or S3 unless enabled. To enable both, add these flags to `gaz.train`:

```sh
--wandb --wandb-run-id pdpspars-gaz \
--s3-uri s3://vcmi-gym/v16/gaz/pdpspars-gaz --s3-region eu-north-1 \
--s3-interval 3600
```

- **W&B:** Authenticate with `wandb login` or `WANDB_API_KEY`. GAZ logs scalar training settings at startup under `config/`, such as `config/learning_rate` (the optimizer's effective rate) and `config/depth`. Booleans are logged as `0` or `1`. Model architecture and environment settings are stored only in the run's Config tab, not as metrics. Self-play, learner, profiling, and optional arena metrics are logged once per completed iteration. Charts use the absolute `iteration` metric as their step, independent of W&B's internal log step. Defaults: project `vcmi-gym`, group `v16-gaz`, name from `--output-dir`. Override with `--wandb-project`, `--wandb-group`, or `--wandb-name`. To continue the W&B run on restart, reuse its ID with `--wandb-run-id` alongside `--resume`. `WANDB_MODE=offline` records metrics locally for later sync.
- **S3:** Use a distinct prefix for each training run and keep it when resuming. GAZ uses the AWS SDK credential chain (or the v15 `AWS_ACCESS_KEY` / `AWS_SECRET_KEY` names). The run archives the input `config.json`, `latest.pt`, and `trainer.pt` under `iteration-000001/` and subsequent iteration prefixes. It uploads on the first iteration, the final iteration of a bounded run, and on completed iteration boundaries after the interval elapses; use `--s3-interval 0` for every iteration. Local checkpoints still save on every iteration. Uploads are synchronous and errors stop the run with the local checkpoint intact. To resume from S3, download the archive's `trainer.pt` and use it as a local `--resume` path with the same training flags.
- **Dry run:** `--dry-run` performs self-play and learner updates in memory and prints the same iteration JSON. It does not create `--output-dir`, replace a checkpoint, or initialize W&B/S3, even if their flags are passed. For a quick check, add `--iterations 1 --games 2 --workers 2 --max-moves 4 --updates 1`.

## Evaluate a frozen checkpoint

Run greedy and full-tree search against BattleAI without self-play, optimizer updates, or checkpoint writes:

```sh
python -m vcmi_gym.rl.v16.gaz.evaluate \
  --config data/v15/pdpspars-202610132318-config.json \
  --weights data/v16/gaz/latest.pt --device cuda \
  --mode compare --games 48 --workers 24 --seed 42 \
  --simulations 128 --root-actions 8 --depth 8
```

Use `--mode greedy` or `--mode search` to run just one mode. To evaluate the original PPO greedily, use `--mode greedy` with its checkpoint and keep the same configuration, seed, game count, and worker count. Each mode plays half its games on each side, and workers start from matching seeds across modes; subsequent battles in a worker are not guaranteed to match after its play diverges. Compare `mean_efficiency` and `win_rate`. Search uses the training objective and turns off Gumbel noise.

Add `--mirror-armies` to mirror the armies, or `--no-mirror-armies` to disable mirroring. Omitting both keeps the selected environment config's setting. Use the same setting for every checkpoint you compare; the JSON result reports the effective `mirror_armies` value.

Against BattleAI, each search step includes the native opponent's replies, so depth counts your model's decisions. For the same two-sided tree as in training, pass `--baseline-weights data/v15/pdpspars-202610132318-model-ppo.pt`. The baseline plays greedily in the real game; search still models both sides with the candidate GNN, as in training. In this mode depth counts actions by either side.

## Verify native restore

After rebuilding the VCMI `mlclient` target, run `python -m vcmi_gym.tools.checkpoint_smoke_v16 --self-play`. This checks two-sided root and nested restores, deterministic action sequences, and terminal outcomes on native terrain. It does not load a model.

## Profile self-play

Add `--profile --eval-games 0` to a short training run. Each iteration adds two objects under `selfplay` in the JSON:

- `inference_profile`: host wall time for graph collation (including legal-action index construction), device transfer, forward calls, and result readback. On CUDA, `cuda_forward_seconds` is a stream-event interval for the forward; it overlaps the host timings and can include kernel launch gaps. Readback may include waiting for CUDA. Do not add the CUDA interval to the host timings.
- `worker_profile`: checkpoint capture, root restores (including the final rewind), speculative simulator steps, and inference round trips (send through reply), with counts for captures, restores, steps, and requests. With `--root-only-checkpointing`, `replayed_steps` counts the speculative steps used to replay known edges. The times are **sums across workers**, not self-play wall time. Round trips include server processing and batching, so they are not an IPC-only measurement.

Compare `selfplay.moves / selfplay.seconds` for throughput and `selfplay.inference.policy_value.graphs / batches` for average model batch size. The worker request count counts round trips, not graphs; one request can contain several graphs and can be split across model batches by `--inference-batch`. Profiling is off by default and does not instrument learner updates or arena games.

## Frozen-checkpoint benchmark

This is a frozen-checkpoint, **one-ply** experiment against a fixed opponent, not a full Gumbel AlphaZero trainer. It compares greedy policy play, top-k value reranking, and Gumbel policy improvement over the same simulator-call budget. It evaluates each candidate once, batches the playable children, and rewinds before committing a real move. There is no sequential halving at this depth and no self-play or optimization loop.

From the repository root, with the v16 connector and training dependencies installed:

```sh
python -m vcmi_gym.rl.v16.gaz.benchmark \
  --config /path/to/config.json --weights /path/to/model-ppo.pt \
  --episodes 4 --workers 1 --budget 8
```

- Battle/reward settings and the value discount come from the training config. `--env-index` picks a `train.env_metas` entry; `--map` can override the map. The default opponent is `BattleAI`; use `--opponent MMAI_MODEL --opponent-model RESOURCE` for a native ONNX opponent.
- Use `--workers 4 --device cuda --episodes 32` to run battles in separate processes with one shared model. Workers submit ready positions independently; policy and value requests are batched separately. `--max-batch` caps graphs per forward and `--batch-wait-ms` caps the extra wait to gather requests. One worker still batches all playable children of a move up to that cap.
- Each mode reports win rate, return, real decisions/sec (including worker startup), speculative branch count, and separate batch sizes and times for policy and value inference. Worker timings are sums across workers, not wall-clock totals. Modes start with the same worker seeds, but later battles in a worker are not guaranteed to be paired after the played actions diverge.

`search()` returns a move plus policy weights over the root's original legal action IDs. Those IDs are local to that decision. The one-ply Q estimate is `reward + gamma * child_value` for playable children and just `reward` at battle end or the v16 round cutoff. Checkpoint restore also rewinds the simulator RNG; the search does not sample independent chance outcomes.
