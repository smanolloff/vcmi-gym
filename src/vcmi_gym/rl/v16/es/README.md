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
- Each iteration plays `2 × directions × games` battles, split evenly by side for each candidate. Candidates within an iteration use the same starting worker seeds and battle assignments. Each candidate starts fresh workers; workers can play multiple games if there are more games than workers. In that case later games start from the native reset stream, not independently reseeded starts. A new seed block is used each iteration. `--workers` parallelizes battles within one candidate, not different perturbations; this is a single-machine implementation, not the paper's distributed system.
- The JSON `before` and `after` records evaluate the unperturbed policies against the same opponent on held-out worker seeds. The `train` records describe the perturbed population, not the saved policy. Evaluate `latest.pt` separately with `python -m vcmi_gym.rl.v16.gaz.evaluate --mode greedy` (pass the same `--config`, and `--baseline-weights` for a neural opponent) to check generalization against a different opponent.
- `latest.pt` is a bare GNN state dict, saved after every completed iteration. Use a new output directory for each run. You can start a fresh run from `latest.pt`, but optimizer and RNG state aren't saved. For a pipeline check, try `--iterations 1 --directions 1 --games 2 --workers 2 --eval-games 0 --max-moves 4`; the cutoff makes this unsuitable for judging strength.
