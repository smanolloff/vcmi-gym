# v15 Gumbel search benchmark

This is a frozen-checkpoint, **one-ply** experiment against a fixed opponent, not a full Gumbel AlphaZero trainer. It compares greedy policy play, top-k value reranking, and Gumbel policy improvement over the same simulator-call budget. It evaluates each candidate once, batches the playable children, and rewinds before committing a real move. There is no sequential halving at this depth and no self-play or optimization loop.

From the repository root, with the v15 connector and training dependencies installed:

```sh
python -m vcmi_gym.v15.gaz.benchmark \
  --config /path/to/config.json --weights /path/to/model-ppo.pt \
  --episodes 4 --workers 1 --budget 8
```

- Use `--model dna` for a v15 DNA checkpoint. Battle/reward settings and the value discount come from the training config. `--env-index` picks a `train.env_metas` entry; `--map` can override the map. The default opponent is `BattleAI`; use `--opponent MMAI_MODEL --opponent-model RESOURCE` for a native ONNX opponent.
- Use `--workers 4 --device cuda --episodes 32` to run battles in separate processes with one shared model. Workers submit ready positions independently; policy and value requests are batched separately. `--max-batch` caps graphs per forward and `--batch-wait-ms` caps the extra wait to gather requests. One worker still batches all playable children of a move up to that cap.
- Each mode reports win rate, return, real decisions/sec (including worker startup), speculative branch count, and separate batch sizes and times for policy and value inference. Worker timings are sums across workers, not wall-clock totals. Modes start with the same worker seeds, but later battles in a worker are not guaranteed to be paired after the played actions diverge.

`search()` returns a move plus policy weights over the root's original legal action IDs. Those IDs are local to that decision. The one-ply Q estimate is `reward + gamma * child_value` for playable children and just `reward` at battle end or the v15 round cutoff. Checkpoint restore also rewinds the simulator RNG; the search does not sample independent chance outcomes.
