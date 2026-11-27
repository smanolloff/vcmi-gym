# v16 Gumbel AlphaZero

## Train with two-sided self-play

Run from the repository root with a v16 connector and VCMI build that support `BattleSession`. Use `VCMIGYM_DEBUG=1` if only the debug connector has `connect_battle`.

```sh
VCMIGYM_DEBUG=1 python -m vcmi_gym.rl.v16.gaz.train \
  --config export/pdpytown-202610132149-config.json \
  --weights export/pdpytown-202610132149-model-ppo.pt \
  --output-dir data/v16/gaz \
  --iterations 10 --games 8 --workers 4 \
  --simulations 16 --root-actions 8 --depth 8 --eval-games 4
```

Use `--device cuda` on a CUDA machine. Omit `--weights` to initialize randomly. GAZ uses one GNN for both policy and value. It accepts bare GNN state dicts and compatible checkpoints with a `model.` prefix. `--env-index` selects the `train.env_metas` entry for battle generation. For a short pipeline check, try `--iterations 1 --games 2 --workers 2 --simulations 4 --root-actions 2 --depth 3 --max-moves 5 --updates 2`. Leave `--max-moves` unset for training unless you want to adjudicate unusually long games as draws.

- **Search:** A worker keeps one root checkpoint, replays paths to expand leaves, and rewinds before committing the selected move. The root uses Gumbel sampling and successive halving; interior traversal allocates visits toward the improved policy. Targets are completed-Q policy weights over **all** legal actions in the root graph, not visit counts. Replay restores RNG, so the tree models each path deterministically; it does not sample chance nodes.
- **Training:** Both sides play with the same frozen checkpoint during collection. Samples store the root graph (including local action IDs), search policy, and final win/draw/loss from the acting side's perspective. Consecutive decisions by the same player do not flip the value sign in search. The round cutoff is treated as a draw. The learner uses ragged policy cross-entropy and MSE on the `tanh`-bounded value output. This value objective is distinct from PPO's shaped return, even when warm-starting from PPO weights.
- **Checkpoints:** `latest.pt` is a bare GNN state dict. `trainer.pt` also contains the optimizer, learner RNG, and completed iteration. Pass `--resume data/v16/gaz/trainer.pt` to continue; replay is refilled rather than loaded. If using the arena after resume, pass the same initial `--weights` to keep the original opponent.
- **Evaluation:** `--eval-games` optionally plays a side-balanced set per mode against the frozen initial policy: greedy new policy vs. initial policy, and new search vs. initial policy. Arena search disables Gumbel noise. Metrics report completed games, cutoffs, inference, and losses; self-play `wins` and `losses` mean side 0 and side 1 wins respectively.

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
