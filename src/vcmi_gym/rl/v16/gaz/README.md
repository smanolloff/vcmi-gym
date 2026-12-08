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
- **Training:** Both sides play with the same frozen checkpoint during collection. Samples store the root graph, search policy, and acting-side value target. The scored objective is `(enemy value lost - own value lost) / total starting army value`, clipped to `[-1, 1]` at battle end or a cutoff. A costly win can score below zero. New runs default to `--value-target remaining`: the critic fits half of `(final efficiency - efficiency so far)` so its target stays in `[-1, 1]`. Search converts its prediction back to efficiency units and backs up the accrued changes with discount 1. `--value-target absolute` fits final efficiency directly. The learner uses ragged policy cross-entropy and value MSE. Cutoffs still count as draws in result metrics.
- **Checkpoints:** `latest.pt` is a bare GNN state dict. `trainer.pt` also contains the optimizer, learner RNG, and completed iteration. Pass `--resume data/v16/gaz/trainer.pt` to continue; replay is refilled rather than loaded. Resuming keeps the saved learning rate unless `--lr-reset` is passed. New runs default to `3e-4`. Worker RNG state is not saved, so resuming does not reproduce the battle or search RNG streams of an uninterrupted run. If using a neural arena opponent, pass the same `--eval-baseline-weights` after resuming.
- **Evaluation:** `--eval-games` plays a side-balanced set per selected mode against **BattleAI**. Use `--eval-mode greedy` to skip search, `--eval-mode search` to skip greedy, or `--eval-mode compare` (default) to run both. Pass `--eval-baseline-weights PATH` to use a frozen greedy neural opponent instead, e.g. the original PPO checkpoint. Arena search disables Gumbel noise. Against BattleAI, depth counts candidate decisions because VCMI plays BattleAI's replies between them. With `--eval-games 12 --eval-interval 3600`, evaluation runs after the first iteration, the final iteration of a bounded run, and any completed iteration where at least an hour has elapsed since the last evaluation finished. The interval defaults to `0` (evaluate every iteration); `--eval-games 0` disables evaluation regardless of the interval. The JSON names the opponent in `arena_opponent` and reports win rate and `mean_efficiency` for each mode. Self-play uses side 0's perspective (`wins` and `losses` mean side 0 and side 1 wins); both arena modes use the candidate's perspective. The separate `vcmi_gym.tools.arena` CLI also prints mean terminal army efficiency alongside win rate against opponents such as BattleAI.

## Check the search teacher before training

From the repository root, compare greedy play, current search, and legacy search on the **same sampled decisions** from an existing GAZ checkpoint. This is a frozen probe; it does not train a student. Use `--device cpu` if CUDA is unavailable, and prefix commands with `VCMIGYM_DEBUG=1` if your native connector requires it.

```sh
python -m vcmi_gym.rl.v16.gaz.distill_probe \
  --config data/v15/pdpspars-202610132318-config.json \
  --weights data/v16/gaz/latest.pt --value-target absolute \
  --output-dir data/v16/gaz-fixed-probe --device cuda --seed 49 \
  --games 24 --holdout-games 8 --workers 8 \
  --simulations 33 --root-actions 4 --depth 12 \
  --rollout-compare-legacy --rollout-pairs-per-game 6 \
  --rollout-sample-rate 0.15 --rollout-max-plies 250
```

The legacy branch uses exact per-node min-max scaling and can spend an unpaired budget remainder on its winner. Current search uses `--q-min-span 0.1` by default, in army-efficiency units, and leaves a visit unused if it cannot be paired at the final comparison. It still uses a soft policy target over all legal actions; the played action need not be its argmax. See `heldout_paired_rollouts` for current search minus greedy and `rollout_teacher.heldout_versus_collection_search` for **legacy minus current**. Report the cutoff counts alongside complete-pair efficiency and win-rate deltas. The probe samples multiple-action positions even when the searches agree; it reuses identical branches. Its per-game cap makes it a sample of the positions reached, not a uniform sample of all possible positions.

To reuse a policy with the remaining-material objective, first fit only the value head on greedy games. The trunk and policy head stay frozen. For example:

```sh
python -m vcmi_gym.rl.v16.gaz.train \
  --config data/v15/pdpspars-202610132318-config.json \
  --weights data/v15/pdpspars-202610132318-model-ppo.pt \
  --output-dir data/v16/gaz-remaining --device cuda --seed 101 \
  --value-target remaining --value-warmup-iterations 3 \
  --iterations 3 --games 24 --workers 8 --updates 32
```

Run the paired probe again with `--weights data/v16/gaz-remaining/latest.pt --value-target remaining`, a new output directory, and without `--rollout-compare-legacy` to check overrides against greedy. Keep the probe seed distinct from the warmup seed. If the frozen teacher improves on greedy, start joint training from the warmed checkpoint:

```sh
python -m vcmi_gym.rl.v16.gaz.train \
  --config data/v15/pdpspars-202610132318-config.json \
  --resume data/v16/gaz-remaining/trainer.pt \
  --output-dir data/v16/gaz-remaining --device cuda --seed 101 \
  --iterations 5 --games 24 --workers 8 --updates 32 \
  --simulations 33 --root-actions 4 --depth 12 --target-diagnostics \
  --eval-games 12 --eval-mode compare
```

`trainer.pt` records the critic objective and value warmup length; older trainer checkpoints resume with the absolute objective. To change objectives, start a new run with `--weights` rather than `--resume`. Bare `latest.pt` files don’t record the objective; pass `--value-target remaining` to standalone `gaz.evaluate` and `gaz.distill_probe` for such a critic. Self-play reports actual `simulations` versus `simulation_budget` and the mean visits per action and maximum depth at the first root comparison.

## Standalone JSON config

Use [`example.json`](example.json) as a starting point. It defines the GAZ options in `training`, the `VcmiEnv` keyword arguments in `environment`, and the GNN architecture in `model`. No v15 config is required:

```sh
python -m vcmi_gym.rl.v16.gaz.train \
  --config src/vcmi_gym/rl/v16/gaz/example.json --device cuda --workers 8
```

Under `training`, use CLI names with underscores (`output_dir`, `learning_rate`, `eval_games`). Values use native JSON types, including `true` and `false` for flags; omit a setting or use `null` to leave it unspecified. Explicit CLI flags win over JSON, which wins over built-in defaults. Use flags such as `--no-wandb`, `--no-dry-run`, and `--no-root-batching` to override a JSON `true`. Provide `output_dir` either in `training` or with `--output-dir`. Relative paths are resolved from the working directory. `--map` overrides `environment.mapname`; `env_index` is only needed for legacy configs with multiple environments.

Omit `weights` and `resume` for a new model. Legacy v15 configs still work. The standalone `gaz.evaluate` command also reads the new `model` and `environment` sections; its evaluation flags are separate from `training`.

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

## Inspect self-play policy targets

Add `--target-diagnostics` to a training run to report `selfplay.target_diagnostics` in the iteration JSON. It uses the root logits search already computed and the exact float32 policy target stored in replay, so it requires no additional inference. To inspect one batch without saving a checkpoint, use `--dry-run --iterations 1 --updates 1 --eval-games 0` with the checkpoint and search settings you want to test.

- `changed_move_rate`: fraction of positions with multiple legal moves where the played search move differed from the pre-search greedy move.
- `target_top_matches_played_rate_on_changed`: among those changed moves, how often the stored target's argmax was the played move.
- `mean_target_prob_played_on_changed` and `mean_target_prob_greedy_on_changed`: mean target mass on the two moves on those same positions.

The counts are always present; rates and means are omitted when their denominator is zero. Gumbel noise can intentionally make the played move differ from the target's argmax, so a mismatch does not by itself indicate a bug. For comparison, repeat with `--gumbel-scale 0`, which removes exploration noise but can change the positions visited. These metrics describe the teacher's targets, not how well the learner fits them.

## Compare soft and hard distillation targets

The one-shot probe collects deterministic search targets with a frozen checkpoint, splits by whole battle, and fits two policy-only students with identical initial weights and minibatches. The hard arm uses the search-selected action; the soft arm uses the GAZ policy target. Neither arm uses value loss or generates more games while fitting. Forced moves are excluded from both fitting and scoring.

```sh
python -m vcmi_gym.rl.v16.gaz.distill_probe \
  --config data/v15/pdpspars-202610132318-config.json \
  --weights data/v16/dyqiqcxe-20261207/latest.pt \
  --output-dir data/v16/distill-dec07 --device cuda \
  --games 24 --holdout-games 6 --workers 16 \
  --simulations 32 --root-actions 8 --depth 32 --updates 200
```

The output directory must be new. It receives `dataset.pkl`, `soft.pt`, `hard.pt`, and `metrics.json`. In the metrics, `changed_agreement` counts matches with the search action when it differed from the original greedy action; `unchanged_agreement` checks agreement on the other multi-action positions. Both are measured on held-out battles. To refit without doing search again, pass `--reuse-dataset` with the original `dataset.pkl`, keep the same teacher weights and model config, and use a new output directory. Only reuse pickle files you generated yourself. Evaluate the saved students with `gaz.evaluate --mode greedy` to measure playing strength.

For a learning curve, use `--updates 25 --measure-at 1 5`. `metrics.json` contains `learning_curves` for both arms on both splits, at step 0, the requested steps, and the final step. Each point reports search-action agreement and mean `KL(warm start || student)` separately where search changed or kept the original greedy action. Intermediate student checkpoints are saved as `soft-u1.pt`, `hard-u1.pt`, and so on; `soft.pt` and `hard.pt` are the final students.

Add `--anchor-unchanged` to fit a third student, `anchored-soft.pt`, with the same initialization and batches. It uses the search soft target on overrides and the frozen warm-start policy distribution where search kept greedy. This replaces the target on those positions rather than adding a second loss. Compare its held-out override agreement and unchanged drift with `soft.pt` before running the greedy arena.

### Check the outcome of search overrides

Set `--rollout-pairs-per-game 6 --rollout-sample-rate 0.5 --rollout-max-plies 200` on `gaz.distill_probe` to collect paired rollouts instead of fitting students. On sampled positions where deterministic search overrides greedy, both branches start from the same checkpoint and use the same frozen greedy policy for both sides after the forced first move. The real game is rewound and then plays the normal search move. Sampling stops at the per-game cap, so the pairs are not a uniform sample of all overrides.

This mode requires fresh games, because an existing dataset does not contain restorable battle states. It saves `rollout_pairs.json` (individual scores, cutoff flags, and indices into the saved `dataset.pkl`) and `metrics.json` (summary for fully completed pairs). The efficiency delta is `search − greedy` from the root player's perspective. Pairs with either branch capped are reported but omitted from the efficiency summary. The results describe these greedy continuations, not the value of the moves under optimal play.

Use `--summarize-rollouts-only --reuse-dataset path/to/dataset.pkl` with the original config and checkpoint and a new output directory to re-report existing paired data without loading a model or starting workers. The report includes a whole-battle bootstrap interval for the overall pair-weighted mean and split-specific results at fixed thresholds for `target probability(search) − target probability(greedy)`. The held-out threshold results are exploratory; don't choose a threshold using those same holdout battles and treat the result as independent validation.

Add `--rollout-teacher-simulations 128` (or another budget greater than `--simulations`) to compare a higher-budget search action on the same sampled roots. Use either this option or `--rollout-compare-legacy`, not both. The higher-budget action is not played in the real game. It reuses the already measured continuation when it agrees with either tested action. `rollout_teacher` reports its action choices and deltas against both references, conditional on the collection search having disagreed with greedy.

Reuse a dataset with higher-budget rollouts and pass `--verified-teacher-min-gain 0.01` to add `verified-teacher.pt`. It learns a one-hot higher-budget action only where both its branch and the greedy branch finish and its measured efficiency gain meets the threshold. On all other positions it matches the frozen warm-start distribution. Train and holdout remain split by battle; `verified_teacher_agreement` and `other_warm_start_agreement` measure success on the two groups. The filter uses recorded outcomes, so it is an offline labeling rule, not a way to choose actions at inference time.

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
