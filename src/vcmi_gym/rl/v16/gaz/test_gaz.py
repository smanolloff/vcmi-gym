"""Tests for one-ply search and batched worker inference."""

from __future__ import annotations

import sys
import unittest
from dataclasses import asdict
from multiprocessing import Pipe, current_process
from threading import Event, Thread
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from numpy.typing import NDArray

from .actors import ActorStats, TargetStats, collect_games, run_batches
from .inference import PipeEndpoint, serve_inference
from .rollouts import RolloutConfig
from .search import search
from .tree import SearchConfig

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

    from ..gnn_model import Observation
    from .actors import _GameSession  # pyright: ignore[reportPrivateUsage]


class FixedNoise:
    """Supply deterministic Gumbel samples to isolate candidate selection."""

    def __init__(self, values: list[float]) -> None:
        self.values: NDArray[np.float64] = np.asarray(values, dtype=np.float64)

    def gumbel(self, *, size: int) -> NDArray[np.float64]:
        """Return the fixture samples for the requested candidates."""
        assert size == self.values.size, size
        return self.values.copy()


class Battle:
    """A rewindable battle fixture with terminal, live, and truncated actions."""

    def __init__(self, ids: tuple[int, ...] = (101, 20, 99, 15)) -> None:
        self.obs: Observation = {"active_action_ids": np.array(ids, dtype=np.int64)}
        self.root: Observation = self.obs
        self.length: int = 0
        self.ended: bool = False
        self.speculating: bool = False
        self.actions: list[int] = []

    def checkpoint(self) -> Observation:
        """Start a speculative rollout from the root."""
        assert not self.speculating
        self.speculating = True
        return self.root

    def restore(self, root: Observation) -> None:
        """Reset the fixture to the saved root."""
        assert self.speculating and root is self.root
        self.obs = root
        self.length = 0
        self.ended = False

    def finish_rollout(self, root: Observation) -> None:
        """Rewind the fixture and end the speculative rollout."""
        self.restore(root)
        self.speculating = False

    def step(self, action: int) -> tuple[Observation, int, bool, bool, dict[str, object]]:
        """Apply the fixture transition for the given action."""
        assert not self.ended and action in cast(NDArray[np.int64], self.obs["active_action_ids"])
        self.actions.append(action)
        self.length += 1
        self.obs = {"active_action_ids": np.array([7]), "source": action}
        self.ended = action in (101, 99)
        return self.obs, {101: 1, 20: 0, 99: -1}[action], action == 101, action == 99, {}


class SearchTest(unittest.TestCase):
    """Check action IDs, bootstrapping, and rewind behavior in one-ply search."""

    def test_rewinds_terminal_and_truncated_branches_and_bootstraps_live_children(self) -> None:
        """Only playable children contribute predicted values."""
        env = Battle()
        calls: list[list[object]] = []

        def values(observations: list[Observation]) -> list[int]:
            calls.append([obs["source"] for obs in observations])
            self.assertFalse(env.speculating)
            return [4]

        rng = np.random.default_rng(7)
        result = search(env, [0.3, 0.2, 0.1, 0], values, rng, budget=3, discount=0.5, gumbel_scale=0)
        self.assertEqual(env.actions, [101, 20, 99])
        self.assertEqual(env.length, 0)
        self.assertFalse(env.ended)
        self.assertIs(env.obs, env.root)
        self.assertEqual(calls, [[20]])
        self.assertEqual(result.action, 20)
        self.assertEqual(result.evaluated_actions, 3)
        np.testing.assert_array_equal(result.action_ids, [101, 20, 99, 15])
        self.assertEqual(np.argmax(result.action_weights), 1)
        self.assertAlmostEqual(result.action_weights.sum(), 1)
        self.assertGreater(cast(np.float64, result.action_weights[-1]), 0)

    def test_gumbel_candidates_use_root_ids_not_flat_slots(self) -> None:
        """Translate the chosen slot back to the legal action ID."""
        env = Battle()
        result = search(env, [3, 0, 1, 0], lambda obs: [0], FixedNoise([0, 5, 0, 0]), budget=1, discount=0.5)
        self.assertEqual(env.actions, [20])
        self.assertEqual(result.action, 20)

    def test_only_action_needs_no_simulation_or_inference(self) -> None:
        """Return a one-hot target for a forced action without stepping."""
        env = Battle((20,))
        result = search(env, [0], None, np.random.default_rng(7), budget=8, discount=0.5)
        self.assertEqual(result.action, 20)
        self.assertEqual(result.evaluated_actions, 0)
        self.assertEqual(env.actions, [])
        np.testing.assert_array_equal(result.action_weights, [1])

    def test_restores_on_step_error(self) -> None:
        """Rewind the battle even if a trial transition raises."""
        env = Battle()
        with self.assertRaises(KeyError):
            search(env, [0, 0, 0, 1], None, np.random.default_rng(7), budget=1, discount=0.5, gumbel_scale=0)
        self.assertFalse(env.speculating)
        self.assertIs(env.obs, env.root)
        self.assertEqual(env.length, 0)


class BatchingTest(unittest.TestCase):
    """Check batching and reply routing across waiting connections."""

    def test_reports_progress_while_waiting_for_an_idle_worker(self) -> None:
        """Report activity even before any inference requests arrive."""
        reports: list[tuple[int, int]] = []
        parent, child = Pipe()
        with parent, child:

            def progress(workers: int, graphs: int) -> None:
                reports.append((workers, graphs))
                child.send(("done", "finished"))

            def predict(kind: str, batch: list[Observation]) -> list[object]:
                raise AssertionError((kind, batch))

            summaries, _ = serve_inference(
                {parent: current_process()},
                predict,
                max_batch=1,
                batch_wait=0,
                on_progress=progress,
                progress_interval=0.01,
            )

        self.assertEqual(reports, [(1, 0)])
        self.assertEqual(summaries, ["finished"])

    def test_batches_value_requests_across_workers_and_routes_results(self) -> None:
        """Combine requests and send each worker only its own ordered replies."""

        def worker(pipe: PipeEndpoint) -> None:
            with pipe:
                pipe.send(("done", pipe.recv()))

        def predict(kind: str, batch: list[Observation]) -> list[str]:
            calls.append((kind, batch))
            return [cast(str, row["name"]).upper() for row in batch]

        calls: list[tuple[str, list[Observation]]] = []
        workers: dict[PipeEndpoint, BaseProcess] = {}
        threads: list[Thread] = []
        for name in "ab":
            parent, child = Pipe()
            child.send(("value", [{"name": f"{name}0"}, {"name": f"{name}1"}]))
            threads.append(Thread(target=worker, args=(child,), daemon=True))
            workers[parent] = current_process()
        for thread in threads:
            thread.start()
        try:
            summaries, stats = serve_inference(workers, predict, max_batch=3, batch_wait=1)
        finally:
            for thread in threads:
                thread.join(timeout=1)
            for parent in workers:
                parent.close()
        self.assertCountEqual(summaries, [["A0", "A1"], ["B0", "B1"]])
        self.assertEqual([len(batch) for _, batch in calls], [3, 1])
        self.assertEqual((stats["value"].batches, stats["value"].graphs), (2, 4))
        self.assertEqual(stats["policy"].batches, 0)


class SchedulingTest(unittest.TestCase):
    """Check that a fast worker can take work while a slower game is still in flight."""

    def test_real_worker_accepts_rollout_batch_options(self) -> None:
        """Exercise the worker's request unpacking without booting VCMI."""
        send = Mock()
        recv = Mock(
            side_effect=[(SearchConfig(), "selfplay", False, False, True, RolloutConfig(1, 1, 10, 1), None), EOFError]
        )
        conn = MagicMock(send=send, recv=recv)
        native_modules = {
            "vcmi_gym.envs.v16.pyconnector": Mock(COMBAT_RESULTS={}, MAX_ROUNDS=100),
            "vcmi_gym.envs.v16.vcmi_env": Mock(),
        }
        with patch.dict(sys.modules, native_modules):
            run_batches(
                cast(PipeEndpoint, conn),
                cast("_GameSession[object]", Mock()),
                np.random.default_rng(1),
                0,
                native_opponent=False,
            )
        send.assert_called_once_with(("done", (asdict(ActorStats()), {}, None)))

    def test_selfplay_dispatches_pending_games_to_the_first_available_worker(self) -> None:
        """A fast worker takes all three queued games before the slow one reports."""
        fast_drained = Event()
        fast_games: list[int] = []
        slow_games: list[int] = []

        def worker(pipe: PipeEndpoint, completed: list[int], *, slow: bool) -> None:
            with pipe:
                _, _, _, diagnostics, record_moves, rollouts, index = cast(
                    tuple[SearchConfig, str, bool, bool, bool, object, int | None], pipe.recv()
                )
                assert diagnostics and not record_moves and rollouts is None
                if slow:
                    assert fast_drained.wait(timeout=5), "Fast worker never drained the queue"
                while index is not None:
                    completed.append(index)
                    pipe.send(("game", ()))
                    index = cast(int | None, pipe.recv())
                timings: dict[str, int | float] = {}
                targets = TargetStats(positions=2 * len(completed), changed=int(slow))
                pipe.send(("done", ({"games": len(completed), "efficiency_sum": 0.0}, timings, targets)))
                if not slow:
                    fast_drained.set()

        def predict(kind: str, observations: list[Observation]) -> list[object]:
            raise AssertionError((kind, observations))

        slow_parent, slow_child = Pipe()
        fast_parent, fast_child = Pipe()
        with slow_parent, fast_parent:
            slow = Thread(target=worker, args=(slow_child, slow_games), kwargs={"slow": True}, daemon=True)
            fast = Thread(target=worker, args=(fast_child, fast_games), kwargs={"slow": False}, daemon=True)
            slow.start()
            fast.start()
            actors: dict[PipeEndpoint, BaseProcess] = {slow_parent: current_process(), fast_parent: current_process()}
            stats = collect_games(
                actors, predict, SearchConfig(), games=5, max_batch=1, batch_wait=0, target_diagnostics=True
            )
            slow.join(timeout=1)
            fast.join(timeout=1)

        self.assertEqual(slow_games, [0])
        self.assertEqual(fast_games, [1, 2, 3, 4])
        self.assertEqual(stats["games"], 5)
        targets = cast(dict[str, int | float], stats["target_diagnostics"])
        self.assertEqual((targets["multi_action_positions"], targets["changed_move_rate"]), (10, 0.1))


if __name__ == "__main__":
    unittest.main()
