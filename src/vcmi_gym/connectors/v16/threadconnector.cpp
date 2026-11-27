// =============================================================================
// Copyright 2024 Simeon Manolov <s.manolloff@gmail.com>.  All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// =============================================================================

#include "threadconnector.h"
#include "ML/model_wrappers/function.h"
#include "common.h"
#include "schema/base.h"
#include "schema/v16/constants.h"
#include "schema/v16/graph.h"
#include "schema/v16/types.h"
#include "ML/model_wrappers/scripted.h"
#include "ML/model_wrappers/path.h"
#include "exporter.h"

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <mutex>
#include <pybind11/cast.h>
#include <pybind11/pybind11.h>
#include <pybind11/detail/common.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <random>
#include <string>
#include <boost/date_time/posix_time/posix_time.hpp>
#include <unistd.h>

#define ASSERT_STATE(id, want) { \
    if((want) != (connstate)) \
        throw VCMIConnectorException(std::string(id) + ": unexpected connector state: want: " + std::to_string(EI(want)) + ", have: " + std::to_string(EI(connstate))); \
}

// Python does not know about some threads and exceptions thrown there
// result in abrupt program termination.
// => use this to set a member var `_error`
//    (the exception must be constructed and thrown in python-aware thread)
#define SET_ERROR(msg) { \
    if (!_shutdown) { \
        std::cerr << boost::str(boost::format("ERROR (only recorded): %1%") % msg); \
        LOG(boost::str(boost::format("ERROR (only recorded): %1%") % msg)); \
        _error = msg; \
    } \
}

#define SHUTDOWN_VCMI_RETURN(ret) { \
    if (_shutdown) { \
        LOG("connector is shutting down"); \
        return ret; \
    } \
}

#define SHUTDOWN_PYTHON_RETURN(ret) { \
    if (_shutdown) { \
        LOG("connector is shutting down"); \
        return {static_cast<int>(ReturnCode::SHUTDOWN), ret}; \
    } \
}

namespace {
    int RandomValidAction(const MMAI::Schema::IState * s) {
        auto any = s->getSupplementaryData();
        const auto * sup = std::any_cast<const MMAI::Schema::V16::ISupplementaryData*>(any);
        const auto * G = sup->getGraph();

        auto activeIds = G->getActiveActionIds();

        if (activeIds.empty()) {
            std::cout << "No valid actions => reset\n";
            return MMAI::Schema::ACTION_RESET;
        }

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dist(0, static_cast<int>(activeIds.size()) - 1);
        int randomIndex = dist(gen);
        const auto id = activeIds[randomIndex];
        return static_cast<int>(id);
    }
}

namespace Connector::V16::Thread {
    namespace S16 = MMAI::Schema::V16;

    std::vector<std::string> Connector::getLogs() {
        return std::vector<std::string>(logs.begin(), logs.end());
    }

    void Connector::log(std::string funcname, std::string msg) {
#if VERBOSE || LOGCOLLECT
        boost::posix_time::ptime t = boost::posix_time::microsec_clock::universal_time();

        // std::string entry = boost::str(boost::format("++ %1% <%2%>[%3%][%4%] <%5%> %6%") \
        //     % boost::posix_time::to_iso_extended_string(t)
        //     % std::this_thread::get_id()
        //     % std::filesystem::path(__FILE__).filename().string()
        //     % (PyGILState_Check() ? "GIL=1" : "GIL=0")
        //     % funcname
        //     % msg
        // );

        std::string entry = boost::str(boost::format("++ %s <%ld/%s>[GIL=%d] <%s> %s")
            % boost::posix_time::to_iso_extended_string(t)
            % static_cast<int64_t>(getpid())
            // % std::this_thread::get_id()
            % to_base36(native_thread_id())
            % PyGILState_Check()
            % funcname
            % msg
        );

#if LOGCOLLECT
        {
            std::unique_lock lock(mlog);
            if (logs.size() == maxlogs)
                logs.pop_front();
            logs.push_back(entry);
        }
#endif // LOGCOLLECT

#if VERBOSE
        {
            std::unique_lock lock(mlog);
            std::cout << entry << "\n";
        }
#endif // VERBOSE
#endif // VERBOSE || LOGCOLLECT
    }

    ReturnCode Connector::_cond_wait(const char* funcname, int id, std::condition_variable &cond, std::unique_lock<std::mutex> &l, int timeoutSeconds, std::function<bool()> &checker) {
        ReturnCode res;
        int i = 0;
        auto start = std::chrono::high_resolution_clock::now();

        while (true) {
            // LOG(boost::str(boost::format("[%s] cond%d.wait/2: checker()...") % funcname % id));
            auto fres = checker();
            // LOG(boost::str(boost::format("[%s] cond%d.wait/2: checker -> %d") % funcname % id % static_cast<int>(fres)));

            // XXX: shutdown is not really supported
            if (_shutdown) {
                LOG("shutdown requested");
                res = ReturnCode::SHUTDOWN;
                break;
            } else if (fres) {
                res = ReturnCode::OK;
                break;
            }

            std::chrono::duration<double, std::chrono::seconds::period> elapsed =
                std::chrono::high_resolution_clock::now() - start;

            if (timeoutSeconds != -1 && elapsed.count() > timeoutSeconds) {
                LOG(boost::str(boost::format("%s: cond%d.wait/2 timed out after %d seconds\n") % funcname % id % elapsed.count()));
                res = ReturnCode::TIMEOUT;
                break;
            }
        }

        LOGFMT("[%s] cond%d.wait/2 -> EXIT %d", funcname % id % static_cast<int>(res));
        return res;
    }

    ReturnCode Connector::cond_wait(const char* funcname, int id, std::condition_variable &cond, std::unique_lock<std::mutex> &l, int timeoutSeconds, std::function<bool()> &pred) {
        std::function<bool()> checker = [&cond, &l, &pred]() -> bool {
            return cond.wait_for(l, std::chrono::milliseconds(100), pred);
        };

        return _cond_wait(funcname, id, cond, l, timeoutSeconds, checker);
    }

    // EOF TEST SIGNAL HANDLING

    const MMAI::Schema::V16::ISupplementaryData* Connector::extractSupplementaryData(const MMAI::Schema::IState *s) {
        LOG("Extracting supplementary data...");
        auto any = s->getSupplementaryData();
        if(!any.has_value()) throw std::runtime_error("extractSupplementaryData: supdata is empty");
        const auto & t = typeid(const MMAI::Schema::V16::ISupplementaryData*);
        auto err = MMAI::Schema::AnyCastError(any, typeid(const MMAI::Schema::V16::ISupplementaryData*));

        if(!err.empty()) {
            LOGFMT("anycast for getSumpplementaryData error: %s", err);
        }

        return std::any_cast<const MMAI::Schema::V16::ISupplementaryData*>(s->getSupplementaryData());
    };

    py::dict Connector::buildObsDict(const MMAI::Schema::IState * s) {
        LOG("Convert IState -> p_dict");
        const auto * sup = extractSupplementaryData(s);
        assert(sup->getType() == MMAI::Schema::V16::ISupplementaryData::Type::REGULAR);

        const auto * G = sup->getGraph();

        auto nodeTypeMap = std::unordered_map<S16::Graph::ElementType, std::string>{};

        auto p_nodesdict = py::dict();
        for (const auto & [type, name, size] : MMAI::Schema::V16::NODE_TYPES)
        {
            const auto & nodes = G->getNodes(type);
            const auto N = static_cast<py::ssize_t>(nodes.size());
            const auto D = static_cast<py::ssize_t>(size);

            auto p_attrs = py::array_t<float, py::array::c_style>({N, D});
            auto info = p_attrs.request();
            auto * ptr = static_cast<float*>(info.ptr);
            auto out = std::span<float>(ptr, N * D);

            std::ranges::fill(out, 0.0f);

            for (std::size_t j = 0; j < N; ++j)
            {
                auto row = out.subspan(j * D, D);
                int written = nodes[j]->encode(row);
                assert(written == D);
            }

            p_nodesdict[py::str(name)] = p_attrs;
            nodeTypeMap.emplace(type, name);
        }

        auto p_edgesdict = py::dict();
        for (const auto & [type, name, endpoints, size] : MMAI::Schema::V16::EDGE_TYPES)
        {
            auto p_edict = py::dict();

            const auto & edges = G->getEdges(type);
            const auto E = static_cast<py::ssize_t>(edges.size());
            const auto D = static_cast<py::ssize_t>(size);

            auto p_attrs = py::array_t<float, py::array::c_style>({E, D});
            auto p_index = py::array_t<int64_t, py::array::c_style>({static_cast<py::ssize_t>(2), E});
            auto mp_index = p_index.mutable_unchecked<2>();

            auto info = p_attrs.request();
            auto * ptr = static_cast<float*>(info.ptr);
            auto out = std::span<float>(ptr, E * D);
            std::ranges::fill(out, 0.0f);

            for (std::size_t j = 0; j < E; ++j)
            {
                auto row = out.subspan(j * D, D);
                const auto * edge = edges[j];
                int written = edge->encode(row);
                if (written != D)
                    throw std::runtime_error("written: " + std::to_string(written) + ": expected: " + std::to_string(D) + " ET=" + std::to_string(EI(edge->getType())));
                assert(written == D);

                const auto & [srcNode, dstNode] = edge->endpoints();
                int64_t isrc = G->getNodeIndex(srcNode);
                int64_t idst = G->getNodeIndex(dstNode);
                mp_index(0, static_cast<py::ssize_t>(j)) = isrc;
                mp_index(1, static_cast<py::ssize_t>(j)) = idst;
            }

            p_edict[py::str("index")] = p_index;
            p_edict[py::str("attrs")] = p_attrs;

            const auto & [src_type, dst_type] = endpoints;
            const auto & src_name = nodeTypeMap.at(src_type);
            const auto & dst_name = nodeTypeMap.at(dst_type);
            const auto key = py::make_tuple(
                py::str(src_name),
                py::str(name),
                py::str(dst_name)
            );
            p_edgesdict[key] = p_edict;
        }

        const auto & activeActionIds = G->getActiveActionIds();
        const auto A = static_cast<py::ssize_t>(activeActionIds.size());
        auto p_activeids = py::array_t<int64_t, py::array::c_style>(A);
        auto mp_activeids = p_activeids.mutable_unchecked<1>();

        // std::stringstream ss;
        // ss << "<CONN> activeActionIds: [";
        for (ssize_t i = 0; i < activeActionIds.size(); ++i)
        {
            mp_activeids(i) = activeActionIds[i];
            // ss << activeActionIds[i] << ", ";
        }
        // ss << "] </CONN>\n";
        // std::cout << ss.str() << std::flush;

        LOG("Creating p_dict...");

        return py::dict(
            py::arg("nodes") = p_nodesdict,
            py::arg("edges") = p_edgesdict,
            py::arg("active_action_ids") = p_activeids
        );
    }

    std::mutex & Connector::decisionMutex(int side) {
        return battleMode ? battleMutex : (side ? m1 : m0);
    }

    std::condition_variable & Connector::decisionCond(int side) {
        return battleMode ? battleCond : (side ? cond1 : cond0);
    }

    int Connector::parkedPlayer() const {
        switch (connstate.load()) {
            case ConnectorState::AWAITING_ACTION_0: return 0;
            case ConnectorState::AWAITING_ACTION_1: return 1;
            default: return -1;
        }
    }

    int Connector::battlePlayer() const {
        if (!battleMode)
            throw VCMIConnectorException("Connect in battle mode first");
        const int player = parkedPlayer();
        if (player < 0)
            throw VCMIConnectorException("No battle decision is awaiting input");
        return player;
    }

    bool Connector::isTerminal(const MMAI::Schema::IState * s) {
        using Global = S16::Graph::NodeAttributes::Global;
        const auto * graph = extractSupplementaryData(s)->getGraph();
        const auto * global = graph->getNodes(S16::Graph::ElementType::NODE_GLOBAL).at(0);
        return global->rawAttributes().at(EI(Global::BATTLE_WINNER)) != EI(S16::CombatResult::NONE);
    }

    py::dict Connector::buildBattleDecision() {
        std::unique_lock lock(battleMutex);
        const int perspective = battlePlayer();
        const bool terminal = isTerminal(state);
        const py::object player = terminal ? py::object(py::none()) : py::object(py::int_(perspective));
        return py::dict(
            py::arg("id") = decisionID,
            py::arg("player") = player,
            py::arg("perspective") = perspective,
            py::arg("terminal") = terminal,
            py::arg("observation") = buildObsDict(state)
        );
    }

    ReturnCode Connector::getState(const char* funcname, int side, MMAI::Schema::Action action_, std::optional<uint64_t> id) {
        LOGFMT("%s called with side=%d", funcname % side);

        auto expstate = side ? ConnectorState::AWAITING_ACTION_1 : ConnectorState::AWAITING_ACTION_0;
        auto &m = decisionMutex(side);
        auto &cond = decisionCond(side);

        LOGFMT("obtain lock%d", side);
        std::unique_lock lock(m);
        LOGFMT("obtain lock%d: done", side);
        ASSERT_STATE(funcname, expstate);
        if (id && *id != decisionID)
            throw VCMIConnectorException("Stale battle decision ID: " + std::to_string(*id));
        if (decisionRequests.at(side))
            throw VCMIConnectorException("Cannot submit an action during a checkpoint operation");
        if (rolloutRoot && action_ == MMAI::Schema::ACTION_RESET)
            throw VCMIConnectorException("Cannot reset while a search session is active");
        if ((battleMode || rolloutRoot) && action_ >= 0 && isTerminal(state))
            throw VCMIConnectorException("Restore or reset before stepping a terminal battle");
        if (id && action_ >= 0) {
            const auto & actions = extractSupplementaryData(state)->getGraph()->getActiveActionIds();
            if (std::ranges::find(actions, action_) == actions.end())
                throw VCMIConnectorException("Illegal action ID for the current battle decision: " + std::to_string(action_));
        }
        if (battleMode && action_ == MMAI::Schema::ACTION_RESET)
            resettingBattle = true;
        if (action_ == MMAI::Schema::ACTION_REWIND)
            throw VCMIConnectorException("Invalid battle action");

        LOGFMT("set this->action = %d", action_);
        action = action_;

        LOG("set connstate = AWAITING_STATE");
        connstate = ConnectorState::AWAITING_STATE;

        LOGFMT("cond%d.notify_one()", side);
        cond.notify_all();

        std::function<bool()> pred = [this, expstate] { return (battleMode ? parkedPlayer() >= 0 : connstate == expstate) || _shutdown; };

        ReturnCode res;

        {
            LOG("release Python GIL");
            py::gil_scoped_release release;

            LOGFMT("cond%1%.wait(lock%1%)", side);
            res = cond_wait(funcname, side, cond, lock, vcmiTimeout, pred);
            LOGFMT("cond%1%.wait(lock%1%): done", side);
        }

        if (!_error.empty()) {
            throw VCMIConnectorException(_error);
        }

        LOGFMT("release lock%d (return)", side);
        return res;
    }

    std::tuple<int, const std::string> Connector::render(int side) {
        SHUTDOWN_PYTHON_RETURN("");
        auto code = getState(__func__, side, MMAI::Schema::ACTION_RENDER_ANSI);
        const auto * sup = extractSupplementaryData(state);
        assert(sup->getType() == MMAI::Schema::V16::ISupplementaryData::Type::ANSI_RENDER);
        LOG("return state->ansiRender");
        return {static_cast<int>(code), sup->getAnsiRender()};
    }

    std::tuple<int, const py::dict> Connector::reset(int side) {
        if (battleMode)
            throw VCMIConnectorException("Use reset_battle in battle mode");
        SHUTDOWN_PYTHON_RETURN(buildObsDict(state)); // reuse last state if shutting down
        std::shared_ptr<const ML::DecisionCheckpoint> root;
        {
            std::unique_lock lock(side ? m1 : m0);
            root = rolloutRoot;
        }
        if (root)
            rewind(side, root, true);
        auto code = getState(__func__, side, MMAI::Schema::ACTION_RESET);
        const auto p_dict = buildObsDict(state);
        LOG("return p_dict");
        return {static_cast<int>(code), p_dict};
    }

    std::tuple<int, const py::dict> Connector::step(int side, MMAI::Schema::Action a) {
        if (battleMode)
            throw VCMIConnectorException("Use step_battle in battle mode");
        if (a == MMAI::Schema::ACTION_RESET)
            return reset(side);
        SHUTDOWN_PYTHON_RETURN(buildObsDict(state)); // reuse last state if shutting down
        auto code = getState(__func__, side, a);
        const auto p_dict = buildObsDict(state);
        LOG("return p_dict");
        return {static_cast<int>(code), p_dict};
    }

    Connector::DecisionReply Connector::requestDecision(int side, DecisionCommand command, std::shared_ptr<const ML::DecisionCheckpoint> snapshot, std::optional<uint64_t> id) {
        if (side != 0 && side != 1)
            throw VCMIConnectorException("Invalid checkpoint side");

        auto &m = decisionMutex(side);
        auto &cond = decisionCond(side);
        auto &pending = decisionRequests.at(side);
        auto request = std::make_shared<DecisionRequest>();
        request->command = command;
        request->checkpoint = std::move(snapshot);
        auto result = request->reply.get_future();
        {
            std::unique_lock lock(m);
            ASSERT_STATE(__func__, side ? ConnectorState::AWAITING_ACTION_1 : ConnectorState::AWAITING_ACTION_0);
            if (id && *id != decisionID)
                throw VCMIConnectorException("Stale battle decision ID: " + std::to_string(*id));
            if (_shutdown || pending)
                throw VCMIConnectorException("Cannot run a checkpoint operation during shutdown or another operation");
            pending = request;
            cond.notify_all();
        }

        std::future_status status;
        {
            py::gil_scoped_release release;
            status = vcmiTimeout < 0
                ? (result.wait(), std::future_status::ready)
                : result.wait_for(std::chrono::seconds(vcmiTimeout));
        }
        if (status != std::future_status::ready) {
            std::unique_lock lock(m);
            if (!request->started) {
                pending.reset();
                throw VCMIConnectorException("Timed out waiting for the checkpoint request");
            }
            lock.unlock();
            py::gil_scoped_release release;
            result.wait();
        }
        return result.get();
    }

    ServerCheckpoint Connector::captureServerCheckpoint(int side) {
        return ServerCheckpoint(std::get<std::shared_ptr<const ML::BattleCheckpoint>>(requestDecision(side, DecisionCommand::CaptureServer)));
    }

    DecisionCheckpoint Connector::checkpoint(int side) {
        if ((red == "MMAI_USER") == (blue == "MMAI_USER") || red == "MMAI_RANDOM" || blue == "MMAI_RANDOM")
            throw VCMIConnectorException("Checkpoint requires one Python-controlled MMAI and a checkpointable opponent");
        return DecisionCheckpoint(std::get<std::shared_ptr<const ML::DecisionCheckpoint>>(requestDecision(side, DecisionCommand::Capture)));
    }

    py::dict Connector::restore(int side, const DecisionCheckpoint & checkpoint, bool finish) {
        if (battleMode)
            throw VCMIConnectorException("Use restore_battle in battle mode");
        rewind(side, checkpoint.snapshot, finish);
        return buildObsDict(state);
    }

    void Connector::rewind(int side, const std::shared_ptr<const ML::DecisionCheckpoint> & checkpoint, bool finish) {
        requestDecision(side, finish ? DecisionCommand::Finish : DecisionCommand::Restore, checkpoint);
        auto &m = decisionMutex(side);
        auto &cond = decisionCond(side);
        auto expected = side ? ConnectorState::AWAITING_ACTION_1 : ConnectorState::AWAITING_ACTION_0;
        std::unique_lock lock(m);
        std::function<bool()> ready = [this, expected] { return (battleMode ? parkedPlayer() >= 0 : connstate == expected) || _shutdown; };
        ReturnCode result;
        {
            py::gil_scoped_release release;
            result = cond_wait(__func__, side, cond, lock, vcmiTimeout, ready);
        }
        if (result != ReturnCode::OK)
            throw VCMIConnectorException("Did not receive a fresh decision after restoring the battle");
    }

    // this is called by a VCMI thread (the runNetwork thread)
    // Python does not know about this thread and exceptions thrown here
    // result in abrupt program termination.
    // => set a member var `_error` to be thrown by python-aware threads
    // Only throw here if this var was previously set and still not thrown
    MMAI::Schema::Action Connector::getAction(const MMAI::Schema::IState* s, int side) {
        SHUTDOWN_VCMI_RETURN(MMAI::Schema::ACTION_RESET);

        LOG("getAction called with side=" + std::to_string(side));

        auto &m = decisionMutex(side);
        auto &cond = decisionCond(side);

        LOGFMT("obtain lock%d", side);
        std::unique_lock lock(m);
        LOGFMT("obtain lock%d: done", side);

        // ANSI rendering re-enters the model callback for the same decision, even at terminal.
        if (battleMode && extractSupplementaryData(s)->getType() != S16::ISupplementaryData::Type::ANSI_RENDER) {
            const bool terminal = isTerminal(s);
            if (terminal && (terminalPublished || resettingBattle))
                return MMAI::Schema::ACTION_RESET;
            terminalPublished = terminal;
            resettingBattle = false;
            ++decisionID;
        }

        if (connstate != ConnectorState::AWAITING_STATE)
            SET_ERROR(boost::str(boost::format("%s: Unexpected connector state: want: %d, have: %d") % __func__ % EI(ConnectorState::AWAITING_STATE) % EI(connstate)));

        LOG("set this->istate = s");
        state = s;

        LOG("set connstate = AWAITING_ACTION_" + std::to_string(side));
        connstate = side
            ? ConnectorState::AWAITING_ACTION_1
            : ConnectorState::AWAITING_ACTION_0;

        LOGFMT("cond%d.notify_all()", side);
        cond.notify_all();

        auto &pending = decisionRequests.at(side);
        std::function<bool()> pred = [this, &pending] { return connstate == ConnectorState::AWAITING_STATE || pending || _shutdown; };

        ReturnCode res;
        for (;;) {
            res = cond_wait(__func__, side, cond, lock, userTimeout, pred);
            if (res != ReturnCode::OK || !pending)
                break;

            auto request = pending;
            request->started = true;
            DecisionReply reply;
            std::exception_ptr failure;
            const bool rewind = request->command == DecisionCommand::Restore || request->command == DecisionCommand::Finish;
            lock.unlock();
            try {
                switch (request->command) {
                    case DecisionCommand::CaptureServer:
                        reply = ML::capture_server_checkpoint();
                        break;
                    case DecisionCommand::Capture:
                        reply = ML::checkpoint(side);
                        break;
                    case DecisionCommand::Restore:
                    case DecisionCommand::Finish:
                        ML::restore_checkpoint(request->checkpoint, request->command == DecisionCommand::Finish);
                        break;
                }
            } catch (const std::exception &) {
                failure = std::current_exception();
            }
            lock.lock();
            pending.reset();
            if (failure) {
                request->reply.set_exception(failure);
                continue;
            }
            if (request->command == DecisionCommand::Capture && !rolloutRoot)
                rolloutRoot = std::get<std::shared_ptr<const ML::DecisionCheckpoint>>(reply);
            if (request->command == DecisionCommand::Finish)
                rolloutRoot.reset();
            if (rewind) {
                state = nullptr;
                connstate = ConnectorState::AWAITING_STATE;
            }
            request->reply.set_value(std::move(reply));
            if (rewind)
                return MMAI::Schema::ACTION_REWIND;
        }

        SHUTDOWN_VCMI_RETURN(MMAI::Schema::ACTION_RESET);

        // the above cond_wait gave priority to a python thread which was
        // waiting in getState. It was supposed to throw any stored errors
        // If it did not (bug) => throw here
        if (!_error.empty()) {
            // need to explicitly print the logs here
            // (this exception won't be handled by python)
            for (auto &msg : logs)
                std::cerr << msg << "\n";
            throw VCMIConnectorException(_error);
        }

        if (res == ReturnCode::TIMEOUT) {
            SET_ERROR(boost::str(boost::format("timeout after %ds while waiting for user\n") % userTimeout));
        } else if (res == ReturnCode::SHUTDOWN) {
            LOG("connector is shutting down...");
        } else if (res != ReturnCode::OK) {
            SET_ERROR(boost::str(boost::format("unexpected return code from cond_wait: %d\n") % EI(res)));
        } else if (connstate != ConnectorState::AWAITING_STATE) {
            SET_ERROR(boost::str(boost::format("unexpected connector state: want: %d, have: %d") % EI(ConnectorState::AWAITING_STATE) % EI(connstate)));
        }

        LOGFMT("release lock%d (return)", side);
        LOGFMT("return Action: %d", action);
        return action;
    }

    // initial connect is a special case and cannot reuse getState()
    std::tuple<int, const py::dict> Connector::connect(int side) {
        LOG("connect called with side=" + std::to_string(side));

        LOG("obtain lock2");
        std::unique_lock lock2(m2);
        LOG("obtain lock2: done");
        if (battleMode)
            throw VCMIConnectorException("Cannot connect a single side in battle mode");

        if (side) {
            if (connectedClient1)
                throw std::runtime_error("A client with side 1 is already connected.");
            connectedClient1 = true;
        } else {
            if (connectedClient0)
                throw std::runtime_error("A client with side 0 is already connected.");
            connectedClient0 = true;
        }

        LOG("cond2.notify_one()");
        cond2.notify_one();

        auto expstate = side ? ConnectorState::AWAITING_ACTION_1 : ConnectorState::AWAITING_ACTION_0;
        auto &m = side ? m1 : m0;
        auto &cond = side ? cond1 : cond0;

        LOGFMT("obtain lock%d", side);
        std::unique_lock lock(m);
        LOGFMT("obtain lock%d: done", side);

        LOG("release lock2");
        lock2.unlock();

        ReturnCode res;


        std::function<bool()> pred = [this, expstate] { return connstate == expstate; };

        {
            LOG("release Python GIL");
            py::gil_scoped_release release;

            LOGFMT("cond%1%.wait(lock%1%)", side);
            res = cond_wait(__func__, side, cond, lock, bootTimeout, pred);
            LOGFMT("cond%1%.wait(lock%1%): done", side);
        }

        auto py_dict = buildObsDict(state);
        LOGFMT("release lock%d (return)", side);
        LOG("return p_dict");
        return {static_cast<int>(res), py_dict};
    }

    py::dict Connector::connectBattle() {
        {
            std::unique_lock lock(m2);
            if (connectedClient0 || connectedClient1 || red != "MMAI_USER" || blue != "MMAI_USER")
                throw VCMIConnectorException("Battle mode requires two unconnected Python-controlled players");
            battleMode = true;
            connectedClient0 = connectedClient1 = true;
            cond2.notify_all();
        }

        ReturnCode result;
        {
            py::gil_scoped_release release;
            std::unique_lock lock(battleMutex);
            std::function<bool()> ready = [this] { return parkedPlayer() >= 0 || _shutdown; };
            result = cond_wait(__func__, 2, battleCond, lock, bootTimeout, ready);
        }
        if (result != ReturnCode::OK)
            throw VCMIConnectorException("Did not receive the first battle decision");
        return buildBattleDecision();
    }

    py::dict Connector::stepBattle(uint64_t id, MMAI::Schema::Action action) {
        if (action < 0)
            throw VCMIConnectorException("Expected a legal battle action ID");
        if (getState(__func__, battlePlayer(), action, id) != ReturnCode::OK)
            throw VCMIConnectorException("Did not receive the next battle decision");
        return buildBattleDecision();
    }

    DecisionCheckpoint Connector::checkpointBattle(uint64_t id) {
        return DecisionCheckpoint(std::get<std::shared_ptr<const ML::DecisionCheckpoint>>(
            requestDecision(battlePlayer(), DecisionCommand::Capture, {}, id)));
    }

    py::dict Connector::restoreBattle(const DecisionCheckpoint & checkpoint, bool finish) {
        rewind(battlePlayer(), checkpoint.snapshot, finish);
        return buildBattleDecision();
    }

    std::string Connector::renderBattle(uint64_t id) {
        if (getState(__func__, battlePlayer(), MMAI::Schema::ACTION_RENDER_ANSI, id) != ReturnCode::OK)
            throw VCMIConnectorException("Did not receive the battle render");
        const auto * sup = extractSupplementaryData(state);
        if (sup->getType() != S16::ISupplementaryData::Type::ANSI_RENDER)
            throw VCMIConnectorException("Expected an ANSI battle render");
        return sup->getAnsiRender();
    }

    py::dict Connector::resetBattle() {
        const int player = battlePlayer();
        std::shared_ptr<const ML::DecisionCheckpoint> root;
        {
            std::unique_lock lock(battleMutex);
            root = rolloutRoot;
        }
        if (root)
            rewind(player, root, true);
        if (getState(__func__, battlePlayer(), MMAI::Schema::ACTION_RESET) != ReturnCode::OK)
            throw VCMIConnectorException("Did not receive a decision after resetting the battle");
        return buildBattleDecision();
    }

    void Connector::start() {
        ASSERT_STATE("start", ConnectorState::NEW);

        setvbuf(stdout, nullptr, _IONBF, 0);
        LOG("start");

        // struct sigaction sa;
        // sa.sa_handler = signal_handler;
        // sa.sa_flags = 0;
        // sigemptyset(&sa.sa_mask);

        // if (sigaction(SIGINT, &sa, nullptr) == -1)
        //     throw std::runtime_error("Error installing signal handler.");

        LOG("obtain lock2");
        std::unique_lock lock2(m2);
        LOG("obtain lock2: done");

        LOG("release Python GIL");
        py::gil_scoped_release release;

        std::function<bool()> predicate = [this] {
            return (connectedClient0 || red != "MMAI_USER")
                && (connectedClient1 || blue != "MMAI_USER");
        };

        LOGFMT("cond2.wait(lock2, %1%s, predicate)", bootTimeout);
        auto res = cond_wait(__func__, 2, cond2, lock2, bootTimeout, predicate);
        if (res == ReturnCode::TIMEOUT) {
            throw VCMIConnectorException(boost::str(boost::format(
                "timeout after %ds while waiting for client (red:%s, blue:%s, connectedClient0: %d, connectedClient1: %d)\n") \
                % bootTimeout % red % blue % connectedClient0 % connectedClient1
            ));
            return;
        } else if (res == ReturnCode::SHUTDOWN) {
            LOG("connector is shutting down...");
            return;
        } else if (res != ReturnCode::OK) {
            throw VCMIConnectorException(boost::str(boost::format(
                "unexpected return code from cond_wait: %d\n") % EI(res)
            ));
            return;
        }

        {
            // Successfully obtaining these locks means the
            // clients are ready and waiting for state
            LOG("obtain lock0");
            std::unique_lock lock0(m0);
            LOG("obtain lock0: done");

            LOG("obtain lock1");
            std::unique_lock lock1(m1);
            LOG("obtain lock1: done");

            LOG("release lock0 and lock1");
        }

        auto f_getAction0 = [this](const MMAI::Schema::IState* s) {
            return this->getAction(s, 0);
        };

        auto f_getAction1 = [this](const MMAI::Schema::IState* s) {
            return this->getAction(s, 1);
        };

        auto f_getValueDummy = [](const MMAI::Schema::IState* s) {
            std::cerr << "WARNING: getValue called, but is not implemented in connector\n";
            return 0.0;
        };

        auto f_getRandomAction = [](const MMAI::Schema::IState* s) {
            return RandomValidAction(s);
        };

        using Side = MMAI::Schema::Side;

        if (red == "MMAI_RANDOM") {
            leftModel = new ML::ModelWrappers::Function(version(), "MMAI_RANDOM", Side::LEFT, f_getRandomAction, f_getValueDummy);
        } else if (red == "MMAI_USER") {
            leftModel = new ML::ModelWrappers::Function(version(), "MMAI_USER_GYM", Side::LEFT, f_getAction0, f_getValueDummy);
        } else if (red == "MMAI_MODEL") {
            // BAI will load the actual model based on leftModel->getName()
            leftModel = new ML::ModelWrappers::Path(redModel);
        } else {
            leftModel = new ML::ModelWrappers::Scripted(red, Side::LEFT);
        }

        if (blue == "MMAI_RANDOM") {
            rightModel = new ML::ModelWrappers::Function(version(), "MMAI_RANDOM", Side::RIGHT, f_getRandomAction, f_getValueDummy);
        } else if (blue == "MMAI_USER") {
            rightModel = new ML::ModelWrappers::Function(version(), "MMAI_USER_GYM", Side::RIGHT, f_getAction1, f_getValueDummy);
        } else if (blue == "MMAI_MODEL") {
            // BAI will load the actual model based on rightModel->getName()
            rightModel = new ML::ModelWrappers::Path(blueModel);
        } else {
            rightModel = new ML::ModelWrappers::Scripted(blue, Side::RIGHT);
        }

        // auto oldcwd = std::filesystem::current_path();

        // This must happen in the main thread (SDL requires it)
        LOG("call init_vcmi(...)");
        init_vcmi(leftModel, rightModel, initargs);

        LOG("set connstate = AWAITING_STATE");
        connstate = ConnectorState::AWAITING_STATE;

        LOG("release lock2");
        lock2.unlock();

        LOG("launch VCMI (will never return)");
        ML::start_vcmi();

        if (!_shutdown)
            std::cerr << "ERROR: ML::start_vcmi() returned, but shutdown is false";
    }

    void Connector::shutdown() {
        _shutdown = true;
        ML::shutdown_vcmi();
    }
}
