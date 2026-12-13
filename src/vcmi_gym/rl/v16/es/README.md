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
- `latest.pt` is a bare GNN state dict, saved after every completed iteration. Use a new output directory for each run. You can start a fresh run from `latest.pt`, but optimizer and RNG state aren't saved. For a pipeline check, try `--iterations 1 --directions 1 --games 2 --workers 2 --eval-games 0 --max-moves 4`; the cutoff makes this unsuitable for judging strength.

## Parallelize perturbation pairs

`--pair-workers N` runs up to `N` mirrored perturbation pairs at once (default: `1`, capped by `--directions`). Each pair evaluates `+noise` and then `−noise` in fresh arenas with the same battle seeds and side assignments. The learner reduces scores in direction order, regardless of which pair finishes first. Each pair regenerates its noise from a direction seed, independently of scheduling.

`--workers` is the maximum number of battle processes **per candidate**, so the combined limit is `pair_workers × workers` (subject to the number of games and the opponent). Pair evaluators reuse their own model replicas but share the selected device. Batching remains per arena: this does not batch observations from different pairs together or distribute jobs across machines. More pair workers use more CPU and device memory, and may contend for one GPU. On interruption, queued pairs are canceled; active pairs can take until their games finish to stop.

For a scaling test, hold directions, games, seed, device, and workers per candidate fixed. Compare `--pair-workers 1`, `2`, and `4` with at least four directions and a fresh output directory per run. Use the `train` records' `seconds` to compare generation wall time. `forward_seconds` sums call durations across concurrent evaluators; do not treat it as additive wall-clock time when forwards can overlap.

## Tune and profile inference

- `--inference-batch N` caps the number of observations in one forward pass (default: `64`). Set it to `1` for an unbatched baseline. It is a cap, not a target: the candidate and frozen neural opponent batch separately.
- `--batch-wait-ms MS` controls how long the inference server can wait for more requests before running a batch (default: `0.001` ms). Set it to `0` to batch only requests that are already ready, or try `1` and `5` to see whether larger batches offset the extra waiting time. Compare moves per second at fixed `--workers`, `--games`, and seed.

Add `--profile-inference` to include these fields in each `train`, `before`, and `after` JSON record:

- `forward_calls`: actual batched GNN calls, including the frozen opponent if it is neural. Decisions with only one legal action skip inference.
- `forward_graphs` and `mean_forward_batch_size`: total battle observations processed and observations per call.
- `forward_seconds` and `mean_forward_ms`: total forward time and milliseconds per call. This excludes graph collation, transfers, and output readback. CUDA uses stream events, CPU uses wall time, and MPS synchronizes around the forward pass.

Means are `null` when there were no forwards. To aggregate a run, sum the calls, graphs, and seconds across `train` records before dividing; don't average the per-iteration means. Use the same profiling setting across worker counts, since timing adds overhead.
