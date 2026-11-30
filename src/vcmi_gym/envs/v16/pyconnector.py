# =============================================================================
# Copyright 2024 Simeon Manolov <s.manolloff@gmail.com>.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distanceributed under the License is distanceributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

"""Typed Python interface to the v16 native VCMI connector."""

from __future__ import annotations

import os
import threading
import warnings
from collections.abc import Callable
from functools import wraps
from importlib import import_module
from logging import Logger
from typing import ClassVar, Concatenate, Protocol, cast

from ..util import log
from ._types import EdgeKey, FeatureSchema, GraphObservation, NativeDecision

TRACE = os.getenv("VCMIGYM_DEBUG", "0") == "1"
_NATIVE_PACKAGE = "build" if TRACE else "rel"


class _Exporter(Protocol):
    def get_max_rounds(self) -> int: ...
    def get_combat_results(self) -> dict[str, int]: ...
    def get_action_types(self) -> dict[str, int]: ...
    def get_node_types(self) -> dict[str, FeatureSchema]: ...
    def get_edge_types(self) -> dict[EdgeKey, FeatureSchema]: ...


class _NativeConnector(Protocol):
    def start(self) -> None: ...
    def shutdown(self) -> None: ...
    def getLogs(self) -> list[str]: ...  # noqa: N802 - Native method name.
    def connect(self, side: int) -> tuple[int, GraphObservation]: ...
    def reset(self, side: int) -> tuple[int, GraphObservation]: ...
    def step(self, side: int, action: int) -> tuple[int, GraphObservation]: ...
    def render(self, side: int) -> tuple[int, str]: ...
    def capture_server_checkpoint(self, side: int) -> object: ...
    def checkpoint(self, side: int) -> object: ...
    def restore(self, side: int, checkpoint: object, finish: bool) -> GraphObservation: ...
    def connect_battle(self) -> NativeDecision: ...
    def step_battle(self, decision_id: int, action: int) -> NativeDecision: ...
    def checkpoint_battle(self, decision_id: int) -> object: ...
    def restore_battle(self, checkpoint: object, finish: bool) -> NativeDecision: ...
    def reset_battle(self) -> NativeDecision: ...
    def render_battle(self, decision_id: int) -> str: ...


class _ConnectorModule(Protocol):
    @property
    def ThreadConnector(self) -> Callable[..., _NativeConnector]: ...  # noqa: N802 - Native class name.


class _Logged(Protocol):
    @property
    def logger(self) -> Logger: ...


_exporter = cast(_Exporter, cast(object, import_module(f"...connectors.{_NATIVE_PACKAGE}.exporter_v16", __package__)))
MAX_ROUNDS = _exporter.get_max_rounds()
COMBAT_RESULTS = _exporter.get_combat_results()
ACTION_TYPES = _exporter.get_action_types()
NODE_TYPES = _exporter.get_node_types()
EDGE_TYPES = _exporter.get_edge_types()


def tracelog[Owner: _Logged, Result, **P](
    func: Callable[Concatenate[Owner, P], Result],
) -> Callable[Concatenate[Owner, P], Result]:
    """Log connector calls in debug mode without changing their signatures."""
    if not TRACE:
        return func

    @wraps(func)
    def wrapper(owner: Owner, /, *args: P.args, **kwargs: P.kwargs) -> Result:
        owner.logger.debug("Begin: %s (args=%s, kwargs=%.80s)", func.__name__, args, repr(kwargs))
        result = func(owner, *args, **kwargs)
        owner.logger.debug("End: %s (return %.80s)", func.__name__, repr(result))
        return result

    return wrapper


class PyConnector:
    """Own a native VCMI thread or share it with a second environment."""

    VCMI_STARTED: ClassVar[bool] = False

    def __init__(
        self, loglevel: str, logtag: str, maxlogs: int, user_timeout: int, vcmi_timeout: int, boot_timeout: int
    ):
        self.loglevel: str = loglevel
        self.logtag: str = f"PyConnector({logtag})"
        self.maxlogs: int = maxlogs
        self.boot_timeout: int = boot_timeout or 99999
        self.vcmi_timeout: int = vcmi_timeout or 99999
        self.user_timeout: int = user_timeout or 99999
        self.logger: Logger = log.get_logger(self.logtag, self.loglevel)
        self.startlock: threading.RLock = threading.RLock()
        self.started: threading.Event = threading.Event()
        self.termlock: threading.RLock = threading.RLock()
        self.finished: threading.Event = threading.Event()
        self.thread: threading.Thread | None = None
        self._connector: _NativeConnector | None = None
        self._owns_thread: bool = True
        self.side: int | None = None

    @property
    def _native(self) -> _NativeConnector:
        connector = self._connector
        assert connector is not None, "VCMI connector has not started"
        return connector

    @property
    def _connected_side(self) -> int:
        side = self.side
        assert side is not None, "VCMI connector has not connected as a player"
        return side

    def _check_thread(self) -> None:
        assert self.thread is not None and self.thread.is_alive(), "VCMI thread is dead."

    @tracelog
    def start(self, main_connector: PyConnector | None = None, **kwargs: object) -> None:
        """Start VCMI or reuse the primary environment's existing thread."""
        if main_connector is not None:
            self.logger.info("Dual-env setup detected, using primary connector VCMI threadconnector.")
            self.thread = main_connector.thread
            self._connector = main_connector._native
            self._owns_thread = False
            return

        if self.__class__.VCMI_STARTED:
            warnings.warn(
                f"A VCMI instance has previously been started in this process (PID={os.getpid()}). "
                "VCMI does not perform full cleanup on shutdown and leaves an inconsistent global state behind. "
                "Attempting to start another VCMI instance will cause undefined behaviour.",
                stacklevel=2,
            )
            raise RuntimeError("Cannot start another VCMI instance in this process.")

        with self.startlock:
            if self.started.is_set():
                warnings.warn("PyConnector is already started", stacklevel=2)
                return

            self.thread = threading.Thread(target=self.start_connector, kwargs=kwargs, name="VCMI", daemon=True)
            self.thread.start()
            self.started.wait()

    def shutdown(self) -> None:
        """Stop an owned thread and release the connector logger."""
        with self.termlock:
            if self.finished.is_set():
                return

            thread = self.thread
            if self._owns_thread and thread is not None and thread.is_alive():
                try:
                    self._native.shutdown()
                    if not self.finished.wait(5):
                        raise RuntimeError("VCMI shutdown timed out after 5s")
                    thread.join()
                    self.logger.info("VCMI shutdown complete")
                except Exception as exc:
                    # The native main loop exits by raising rather than by returning.
                    self.logger.info("VCMI thread terminated with: %s", exc)

            self.finished.set()
            for handler in self.logger.handlers[:]:
                self.logger.removeHandler(handler)
                handler.close()

    def _player_call[Result](self, func: Callable[[int], tuple[int, Result]]) -> Result:
        try:
            self._check_thread()
            code, result = func(self._connected_side)
            assert code == 0, f"bad return code: {code}"
            return result
        except Exception as exc:
            self.logger.error("Exception caught: %s\nConnector log dump:", exc)
            for msg in self._native.getLogs():
                print(msg)
            raise

    @tracelog
    def reset(self) -> GraphObservation:
        """Reset the battle for the connected player."""
        return self._player_call(self._native.reset)

    @tracelog
    def step(self, action: int) -> GraphObservation:
        """Apply a local action and return the next observation."""
        return self._player_call(lambda side: self._native.step(side, action))

    @tracelog
    def capture_server_checkpoint(self) -> object:
        """Capture server battle state without consuming the current decision."""
        self._check_thread()
        return self._native.capture_server_checkpoint(self._connected_side)

    @tracelog
    def checkpoint(self) -> object:
        """Save the current player decision."""
        self._check_thread()
        return self._native.checkpoint(self._connected_side)

    @tracelog
    def restore(self, checkpoint: object, *, finish: bool = False) -> GraphObservation:
        """Restore a saved player decision."""
        self._check_thread()
        return self._native.restore(self._connected_side, checkpoint, finish)

    @tracelog
    def render(self) -> str:
        """Render the current battle for the connected player."""
        return self._player_call(self._native.render)

    def connect_battle(self) -> NativeDecision:
        """Publish the first decision for a two-sided session."""
        return self._native.connect_battle()

    def step_battle(self, decision_id: int, action: int) -> NativeDecision:
        """Play the action for the side that owns the published decision."""
        return self._native.step_battle(decision_id, action)

    def checkpoint_battle(self, decision_id: int) -> object:
        """Checkpoint a published two-sided decision."""
        return self._native.checkpoint_battle(decision_id)

    def restore_battle(self, checkpoint: object, *, finish: bool = False) -> NativeDecision:
        """Rewind the battle and publish its restored decision."""
        return self._native.restore_battle(checkpoint, finish)

    def reset_battle(self) -> NativeDecision:
        """Start a fresh battle in the same session."""
        return self._native.reset_battle()

    def render_battle(self, decision_id: int) -> str:
        """Render the current two-sided decision."""
        return self._native.render_battle(decision_id)

    @tracelog
    def connect_as(self, perspective: str) -> GraphObservation:
        """Connect to the attacker or defender side."""
        self.side = 0 if perspective == "attacker" else 1
        return self._player_call(self._native.connect)

    @tracelog
    def start_connector(self, **kwargs: object) -> None:
        """Create the native connector and enter its VCMI main loop."""
        self.logger.info("Starting VCMI")
        if TRACE:
            print("Using debug connector...")
        module = cast(
            _ConnectorModule, cast(object, import_module(f"...connectors.{_NATIVE_PACKAGE}.connector_v16", __package__))
        )
        # print("VCMI connector kwargs: %s" % kwargs)
        self.logger.debug("VCMI connector kwargs: %s", kwargs)
        self._connector = module.ThreadConnector(
            maxlogs=self.maxlogs,
            bootTimeout=self.boot_timeout,
            vcmiTimeout=self.vcmi_timeout,
            userTimeout=self.user_timeout,
            **kwargs,
        )
        self.__class__.VCMI_STARTED = True
        self.started.set()
        self._native.start()
        self.finished.set()
