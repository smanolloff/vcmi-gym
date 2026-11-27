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
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

import types
import os
import threading
import warnings

from collections import OrderedDict

from ..util import log

if (os.getenv("VCMIGYM_DEBUG", None) == "1"):
    from ...connectors.build import exporter_v15 as exporter
else:
    from ...connectors.rel import exporter_v15 as exporter

MAX_ROUNDS = exporter.get_max_rounds()
COMBAT_RESULTS = exporter.get_combat_results()
ACTION_TYPES = exporter.get_action_types()

# NODE_TYPES:
# {
#   "Global": {
#       "size": 10
#       "attributes": [
#           {'name': 'BATTLE_WINNER', 'encoding': 'CATEGORICAL', 'size': 4, 'vmax': 3},
#           {'name': 'BATTLE_ROUND', 'encoding': 'LINNORM', 'size': 1, 'vmax': 31},
#           ...
#       ]
#   },
#   "Player": {...},
#   "Hex": {...}
#   ...
# }
NODE_TYPES = exporter.get_node_types()

# EDGE_TYPES:
# {
#   ("Global", "To", "Player"): {
#       "size": 0
#       "attributes": []
#   },
#   ("Hex", "Adjacent", "Hex"): {
#       "size": 6,
#       "attributes": [
#           {"name": "DIRECTION", "encoding": "CATEGORICAL", "size": 6, "vmax": 5}
#       ]
#   }
#   ...
# }
EDGE_TYPES = exporter.get_edge_types()

# HEX_STATE_MAP = types.MappingProxyType(OrderedDict([(state, i) for i, state in enumerate(EXPORTER.get_hex_states())]))

TRACE = os.getenv("VCMIGYM_DEBUG", None) == "1"
MAXLEN = 80

# # Same as connector's P_Result, but with values converted to ctypes
# # TODO: this class is redundant, return original result to VcmiEnv instead
# class PyResult():
#     def __init__(self, result):
#         self.state = result.get_state()
#         self.mask = result.get_action_mask()
#         self.links_dict = result.get_links_dict().items()
#         self.errcode = result.get_errcode()

def tracelog(func, maxlen=MAXLEN):
    if not TRACE:
        return func

    def wrapper(*args, **kwargs):
        this = args[0]
        this.logger.debug("Begin: %s (args=%s, kwargs=%s)" % (func.__name__, args[1:], log.trunc(repr(kwargs), maxlen)))
        result = func(*args, **kwargs)
        this.logger.debug("End: %s (return %s)" % (func.__name__, log.trunc(repr(result), maxlen)))
        return result

    return wrapper

class PyConnector():
    VCMI_STARTED = False

    #
    # MAIN PROCESS
    #
    def __init__(self, loglevel, logtag, maxlogs, user_timeout, vcmi_timeout, boot_timeout, allow_retreat, main_connector=None):
        self.loglevel = loglevel
        self.logtag = f"PyConnector({logtag})"
        self.maxlogs = maxlogs
        self.boot_timeout = boot_timeout or 99999
        self.vcmi_timeout = vcmi_timeout or 99999
        self.user_timeout = user_timeout or 99999
        self.logger = log.get_logger(self.logtag, self.loglevel)
        self.startlock = threading.RLock()
        self.started = threading.Event()
        self.termlock = threading.RLock()
        self.finished = threading.Event()

    @tracelog
    def start(self, main_connector=None, **kwargs):
        if main_connector:
            self.logger.info("Dual-env setup detected, using primary connector VCMI threadconnector.")
            self.thread = main_connector.thread
            self._connector = main_connector._connector
            return

        if self.__class__.VCMI_STARTED:
            warnings.warn(
                f"A VCMI instance has previously been started in this process (PID={os.getpid()}). "
                "VCMI does not perform full cleanup on shutdown and leaves an inconsistent global state behind. "
                "Attempting to start another VCMI instance will cause undefined behaviour."
            )
            raise RuntimeError("Cannot start another VCMI instance in this process.")

        with self.startlock:
            if self.started.is_set():
                warnings.warn("PyConnector is already started")
                return

            self.thread = threading.Thread(
                target=self.start_connector,
                kwargs=kwargs,
                name="VCMI",
                daemon=True
            )

            self.thread.start()
            self.started.wait()

    def shutdown(self):
        with self.termlock:
            if self.finished.is_set():
                return

            if hasattr(self, "thread") and not hasattr(self, "main_connector"):
                try:
                    if self.thread.is_alive():
                        self._connector.shutdown()
                        if self.finished.wait(5):
                            self.thread.join()
                            self.logger.info("VCMI shutdown complete")
                        else:
                            raise Exception("VCMI shutdown timed out after 5s")
                except Exception as e:
                    # XXX: the VCMI thread [[noreturn]] and terminates only through exceptions
                    # self.logger.error("Could not join self.thread: %s" % str(e))
                    self.logger.info("self.thread terminated with: %s" % str(e))

            self.finished.set()

            for handler in self.logger.handlers:
                self.logger.removeHandler(handler)
                handler.close()
            del self.logger

    @tracelog
    def reset(self):
        try:
            assert self.thread.is_alive(), "VCMI thread is dead."
            code, res = self._connector.reset(self.side)
            assert code == 0, "bad return code: %s" % code
            return res
        except Exception as e:
            self.logger.error(f"Exception caught: {str(e)}\nConnector log dump:")
            for msg in self._connector.getLogs():
                print(msg)
            raise

    @tracelog
    def step(self, action):
        try:
            assert self.thread.is_alive(), "VCMI thread is dead."
            code, res = self._connector.step(self.side, action)
            assert code == 0, "bad return code: %s" % code
            return res
        except Exception as e:
            self.logger.error(f"Exception caught: {str(e)}\nConnector log dump:")
            for msg in self._connector.getLogs():
                print(msg)
            raise

    @tracelog
    def capture_server_checkpoint(self):
        """Capture server battle state without consuming the current decision."""
        assert self.thread.is_alive(), "VCMI thread is dead."
        return self._connector.capture_server_checkpoint(self.side)

    @tracelog
    def checkpoint(self):
        assert self.thread.is_alive(), "VCMI thread is dead."
        return self._connector.checkpoint(self.side)

    @tracelog
    def restore(self, checkpoint, *, finish=False):
        assert self.thread.is_alive(), "VCMI thread is dead."
        return self._connector.restore(self.side, checkpoint, finish)

    @tracelog
    def render(self):
        try:
            assert self.thread.is_alive(), "VCMI thread is dead."
            print
            code, res = self._connector.render(self.side)
            assert code == 0, "bad return code: %s" % code
            return res
        except Exception as e:
            self.logger.error(f"Exception caught: {str(e)}\nConnector log dump:")
            for msg in self._connector.getLogs():
                print(msg)
            raise

    def connect_battle(self):
        return self._connector.connect_battle()

    def step_battle(self, decision_id, action):
        return self._connector.step_battle(decision_id, action)

    def checkpoint_battle(self, decision_id):
        return self._connector.checkpoint_battle(decision_id)

    def restore_battle(self, checkpoint, *, finish=False):
        return self._connector.restore_battle(checkpoint, finish)

    def reset_battle(self):
        return self._connector.reset_battle()

    def render_battle(self, decision_id):
        return self._connector.render_battle(decision_id)

    @tracelog
    def connect_as(self, perspective):
        try:
            assert self.thread.is_alive(), "VCMI thread is dead."
            self.side = 0 if perspective == "attacker" else 1
            code, res = self._connector.connect(self.side)
            assert code == 0, "bad return code: %s" % code
            return res
        except Exception as e:
            self.logger.error(f"Exception caught: {str(e)}\nConnector log dump:")
            for msg in self._connector.getLogs():
                print(msg)
            raise

    #
    # This method is the SUB-THREAD
    # It never returns (enters infinite loop in vcmi's main function)
    #
    @tracelog
    def start_connector(self, **kwargs):
        self.logger.info("Starting VCMI")

        if (os.getenv("VCMIGYM_DEBUG", None) == "1"):
            print("Using debug connector...")
            from ...connectors.build import connector_v15
        else:
            from ...connectors.rel import connector_v15

        print("VCMI connector kwargs: %s" % str(kwargs))
        self.logger.debug("VCMI connector kwargs: %s" % str(kwargs))
        self._connector = connector_v15.ThreadConnector(
            maxlogs=self.maxlogs,
            bootTimeout=self.boot_timeout,
            vcmiTimeout=self.vcmi_timeout,
            userTimeout=self.user_timeout,
            **kwargs
        )

        self.__class__.VCMI_STARTED = True
        self.started.set()
        self._connector.start()
        self.finished.set()
