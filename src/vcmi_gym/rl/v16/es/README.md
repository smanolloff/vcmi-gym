# v16 Evolution Strategies

Fine-tune a pretrained GNN for **greedy play** using mirrored Gaussian perturbations of its policy head. The GNN trunk and value head remain unchanged. No search, critic targets, or backpropagation through battles are used.

From the repository root, with the v16 native connector and VCMI installed:

```sh
python -m vcmi_gym.rl.v16.es.train \
  --config data/v15/pdpspars-202610132318-config.json \
  --weights data/v15/pdpspars-202610132318-model-ppo.pt \
  --output-dir data/v16/es/pdpspars \
  --iterations 5 --directions 8 --games 4 --workers 4 --eval-games 12
```

- By default the opponent is a frozen copy of `--weights`. Use `--opponent-weights PATH` to choose another compatible GNN, or `--opponent battleai` for the native AI. Use `--device cuda` for GPU inference or `VCMIGYM_DEBUG=1` if your build only exposes the two-sided `BattleSession` in its debug connector.
- By default, ES optimizes GAZ's candidate-side army efficiency: enemy value lost minus own value lost, divided by total starting army value and clipped to `[-1, 1]`. It uses the score at the cutoff if a game is cut short, and can score a costly win negatively. Win rate is still reported; choose `--objective win-rate` to optimize it instead (draws and cutoffs count as non-wins). If every perturbation pair ties, the iteration skips the update.
- Each iteration plays `2 × directions × games` battles, split evenly by side for each candidate. Candidates within an iteration use the same starting worker seeds and battle assignments. Each candidate starts fresh workers; workers can play multiple games if there are more games than workers. In that case later games start from the native reset stream, not independently reseeded starts. A new seed block is used each iteration.
- The JSON `before` and `after` records evaluate the unperturbed policies against the same opponent on held-out worker seeds. The `train` records describe the perturbed population, not the saved policy. Evaluate `latest.pt` separately with `python -m vcmi_gym.rl.v16.gaz.evaluate --mode greedy` (pass the same `--config`, and `--baseline-weights` for a neural opponent) to check generalization against a different opponent.
- `latest.pt` is a bare GNN state dict for evaluation or a fresh run. Use `trainer.pt` to resume. For a pipeline check, try `--iterations 1 --directions 1 --games 2 --workers 2 --eval-games 0 --max-moves 4`; the cutoff makes this unsuitable for judging strength.

## Parallelize perturbation pairs

`--pair-workers N` runs up to `N` mirrored perturbation pairs at once (default: `1`, capped by `--directions`). Each pair evaluates `+noise` and then `−noise` in fresh arenas with the same battle seeds and side assignments. The learner reduces scores in direction order, regardless of which pair finishes first. Each pair regenerates its noise from a direction seed, independently of scheduling.

`--workers` is the maximum number of battle processes **per candidate**, so the combined limit is `pair_workers × workers` (subject to the number of games and the opponent). Local pair evaluators reuse their own model replicas but share the selected device. Batching remains per arena; it does not batch observations from different pairs together. More pair workers use more CPU and device memory, and may contend for one GPU. On interruption, queued pairs are canceled; active pairs can take until their games finish to stop.

For a scaling test, hold directions, games, seed, device, and workers per candidate fixed. Compare `--pair-workers 1`, `2`, and `4` with at least four directions and a fresh output directory per run. Use the `train` records' `seconds` to compare generation wall time. `forward_seconds` sums call durations across concurrent evaluators; do not treat it as additive wall-clock time when forwards can overlap.

## Add or remove machines during a run

Use `--listen` to make the training process the coordinator. Keep the listener on loopback and use SSH tunnels from trusted worker machines (or place the listener behind a private HTTPS reverse proxy). The built-in listener is plain HTTP; **do not expose it directly to the internet**. Set a random shared `VCMI_ES_TOKEN` on the coordinator and every worker, for example generate it with `python -c 'import secrets; print(secrets.token_urlsafe(32))'`. Share it privately and load it into the environment before launching the commands.

On the first machine, start from the repository root:

```sh
python -m vcmi_gym.rl.v16.es.train \
  --listen 127.0.0.1:8765 \
  --config data/v15/pdpspars-202610132318-config.json \
  --weights data/v15/pdpspars-202610132318-model-ppo.pt \
  --output-dir data/v16/es/distributed \
  --device cuda --directions 16 --pair-workers 1 \
  --workers 4 --games 4 --batch-wait-ms 0 --eval-games 24 --eval-every 10
```

On **each** rented machine, install the same `vcmi-gym` revision, PyTorch version, compatible v16 VCMI/connector build, and the same game assets and map. Then, with the same token in your environment:

```sh
ssh -fNT -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8765:127.0.0.1:8765 user@coordinator-host
python -m vcmi_gym.rl.v16.es.worker --server http://127.0.0.1:8765 --device cuda
```

- Each worker command evaluates one pair at a time, using its own device. `--workers`, `--games`, and the other arena settings come from the coordinator so battle assignments match regardless of which machine claims the job. The worker downloads the config at startup and uses either matching local checkpoints or downloads the checkpoints. It downloads only the policy-head vector once per generation it works on. Per-pair messages contain seeds, lease IDs, and scalar result metrics. No shared filesystem is required.
- Workers report download progress and retries, model loading, idle waits, battle progress, and result submission on stderr. The worker's `--progress-interval` defaults to 10 seconds; use `--progress-interval 2` for faster updates or `0` for stage changes only.
- Workers can join while a generation is in progress. They take unclaimed pairs if available or wait for the next generation. The coordinator waits for every pair before updating. `local_pair_workers` (also logged as `pair_workers` for compatibility) is the local concurrency limit, not a node count. `local_pairs` and `remote_pairs` count completed pairs per generation. Use more directions than the total number of evaluators to keep late joiners and faster machines busy; that also increases the battles per generation.
- Stop or kill a worker when you no longer want to rent it. Work becomes available again if it stops renewing its lease (`--lease-seconds`, default `30`). The coordinator rejects late or duplicate results. `--pair-workers 0` runs a coordinator with no local training evaluator; without any connected worker, it waits. Held-out matches, if enabled, still run on the coordinator.
- The queue and leases are in memory. If the coordinator stops, resume from `trainer.pt` and reconnect workers as needed; the unfinished generation is replayed. Workers are trusted: the token authorizes them to download the checkpoints, claim work, and submit results. The handshake checks the PyTorch version; you are responsible for keeping VCMI assets and runtime settings compatible across machines.

### Reuse checkpoints on a worker

If the worker already has the checkpoint, pass its local path. Set `--cache-dir` to retain verified downloads on that machine for future worker startups:

```sh
python -m vcmi_gym.rl.v16.es.worker \
  --server http://127.0.0.1:8765 --device cuda \
  --weights data/v15/pdpspars-202610132318-model-ppo.pt \
  --cache-dir ~/.cache/vcmi-gym/es
```

Use `--opponent-weights` for a separate local opponent checkpoint. A file is reused only if its SHA-256 matches what the coordinator advertises. A mismatch falls back to downloading; the worker does not overwrite your supplied file. If the coordinator serves a different checkpoint after resuming, the worker needs a matching copy of that file too. The config and each generation's current policy head still come from the coordinator. Older coordinators that do not advertise checksums still work, but the worker downloads their checkpoints instead of guessing that a local file matches.

## Log to Weights & Biases

On the trainer or coordinator only, authenticate W&B (`wandb login` or set `WANDB_API_KEY`) and append:

```sh
--wandb --wandb-project vcmi-gym --wandb-group v16-es --wandb-name my-es-run
```

W&B is off by default. Omit `--wandb-name` to name the run after its output directory. Workers need neither W&B flags nor credentials. There is one W&B run with `train/*` metrics per generation (including `remote_pairs` and throughput), plus `eval/*` for the held-out policy. With evaluation enabled, ES measures the starting policy at iteration 0, evaluates every `--eval-every N` completed generations, and evaluates the final policy on a bounded run. Unbounded runs default to `--eval-every 10`; bounded runs default to before/after only. Evaluations use the same held-out seeds and opponent and run only on the coordinator. Before an initial or periodic evaluation, the coordinator opens the next generation so remote workers can play its pairs while evaluation runs. Local evaluators join the training queue after evaluation finishes. The update still waits for all pairs and for evaluation to finish. A bounded run's final evaluation has no next generation, so remote workers can exit. The coordinator prints evaluation progress to stderr every 10 seconds by default; change this with `--eval-progress-interval`. Set `--eval-games 0` to disable all evaluation. For overlapped generations, `train/seconds` includes the evaluation window; `train/evaluation_window_seconds` reports its duration, not how long remote workers were active. `--profile-inference` adds forward timings and counts. Use `eval/mean_efficiency` to compare policy strength; `train/population_mean_efficiency` describes the perturbed candidates, not the saved policy. JSON output and local checkpoints are unchanged by enabling W&B; checkpoint files are not uploaded.

## Resume training and its W&B run

Stop the old trainer before resuming in the same directory. To run 20 **additional** generations:

```sh
python -m vcmi_gym.rl.v16.es.train \
  --resume data/v16/es/distributed/trainer.pt --iterations 20
```

Omit `--iterations` on either a new run or a resumed run to train until you stop it with Ctrl-C. The last completed generation is already saved; an interrupted generation is replayed on resume.

`trainer.pt` is written atomically at generation boundaries and contains the model, Adam state, perturbation RNG, completed generation, run options, and W&B identity. The trainer restores the original config and frozen opponent paths, so keep those files available. It restores the listener, too; set `VCMI_ES_TOKEN` again for distributed runs. You can override device, local pair concurrency, listener, batching and profiling, or held-out game count. Settings that define the training experiment (such as the seed, number of directions, and battle worker assignments) stay fixed. Worker leases and incomplete battle results are not restored.

If W&B was enabled, the trainer reopens the saved online run under the same entity and project and keeps logging at the existing `iteration` axis. It fails rather than silently creating a new run if W&B cannot resume that ID. Use the same W&B server and credentials; W&B offline mode does not support resuming an existing run. Use `--no-wandb` to continue without logging; the run ID stays in the checkpoint for later `--wandb` use. The baseline evaluation is not repeated after the first completed generation. Held-out seeds are reserved separately from training seeds, so extending the run does not train on the original held-out battles.

Older `latest.pt` files without a `trainer.pt` can only warm-start a new run with `--weights`.

Each coordinator launch logs its settings as one W&B history row at the current iteration (`0` for a new run, or the checkpoint iteration on resume). Look under `config/training/*`, `config/model/*`, and `config/environment/*`, not the Config tab. Numbers are chartable, booleans are `0` or `1`, and strings and arrays are recorded as text (arrays use JSON). The coordinator does not send auth tokens or collect worker-local flags.

Coordinator JSON records include a UTC `timestamp`. Coordinator and worker progress messages use the same UTC format (for example, `[2026-12-14T16:06:30.123Z]`) so you can compare evaluation and pair timings across hosts. Keep the host clocks synchronized.

## Tune and profile inference

- `--inference-batch N` caps the number of observations in one forward pass (default: `64`). Set it to `1` for an unbatched baseline. It is a cap, not a target: the candidate and frozen neural opponent batch separately.
- `--batch-wait-ms MS` controls how long the inference server can wait for more requests before running a batch (default: `0.001` ms). Set it to `0` to batch only requests that are already ready, or try `1` and `5` to see whether larger batches offset the extra waiting time. Compare moves per second at fixed `--workers`, `--games`, and seed.

Add `--profile-inference` to include these fields in each `train`, `before`, and `after` JSON record:

- `forward_calls`: actual batched GNN calls, including the frozen opponent if it is neural. Decisions with only one legal action skip inference.
- `forward_graphs` and `mean_forward_batch_size`: total battle observations processed and observations per call.
- `forward_seconds` and `mean_forward_ms`: total forward time and milliseconds per call. This excludes graph collation, transfers, and output readback. CUDA uses stream events, CPU uses wall time, and MPS synchronizes around the forward pass.

Means are `null` when there were no forwards. To aggregate a run, sum the calls, graphs, and seconds across `train` records before dividing; don't average the per-iteration means. Use the same profiling setting across worker counts, since timing adds overhead.
