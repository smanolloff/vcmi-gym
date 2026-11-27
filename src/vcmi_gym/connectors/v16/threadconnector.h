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

#pragma once

#include <condition_variable>
#include <thread>
#include <atomic>
#include <array>
#include <deque>
#include <future>
#include <iostream>
#include <optional>
#include <variant>

#include "ML/MLClient.h"
#include "schema/v16/types.h"
#include "exporter.h"

namespace Connector::V16::Thread {
    enum ConnectorState : uint8_t{
        NEW,
        AWAITING_ACTION_0,
        AWAITING_ACTION_1,
        AWAITING_STATE,
    };

    class VCMIConnectorException : public std::exception {
        std::string msg_;
    public:
        explicit VCMIConnectorException(const std::string& message) : msg_(message) {}
        const char* what() const noexcept override { return msg_.c_str(); }
    };

    class ServerCheckpoint {
        std::shared_ptr<const ML::BattleCheckpoint> snapshot;

    public:
        explicit ServerCheckpoint(std::shared_ptr<const ML::BattleCheckpoint> snapshot) : snapshot(std::move(snapshot)) {}
    };

    class DecisionCheckpoint {
        friend class Connector;
        std::shared_ptr<const ML::DecisionCheckpoint> snapshot;

    public:
        explicit DecisionCheckpoint(std::shared_ptr<const ML::DecisionCheckpoint> snapshot) : snapshot(std::move(snapshot)) {}
    };

    class Connector {
        using DecisionReply = std::variant<std::monostate, std::shared_ptr<const ML::BattleCheckpoint>, std::shared_ptr<const ML::DecisionCheckpoint>>;
        enum class DecisionCommand { CaptureServer, Capture, Restore, Finish };
        struct DecisionRequest {
            DecisionCommand command;
            std::shared_ptr<const ML::DecisionCheckpoint> checkpoint;
            std::promise<DecisionReply> reply;
            bool started = false;
        };
        std::array<std::shared_ptr<DecisionRequest>, 2> decisionRequests;
        std::shared_ptr<const ML::DecisionCheckpoint> rolloutRoot;
        DecisionReply requestDecision(int side, DecisionCommand command, std::shared_ptr<const ML::DecisionCheckpoint> checkpoint = {}, std::optional<uint64_t> id = {});
        void rewind(int side, const std::shared_ptr<const ML::DecisionCheckpoint> & checkpoint, bool finish);
        std::mutex m0;
        std::mutex m1;
        std::mutex m2;
        std::mutex mlog;
        std::condition_variable cond0;
        std::condition_variable cond1;
        std::condition_variable cond2;

        std::atomic<bool> battleMode = false;
        std::mutex battleMutex;
        std::condition_variable battleCond;
        uint64_t decisionID = 0;
        bool terminalPublished = false;
        bool resettingBattle = false;

        std::mutex & decisionMutex(int side);
        std::condition_variable & decisionCond(int side);
        int parkedPlayer() const;
        int battlePlayer() const;
        bool isTerminal(const MMAI::Schema::IState * s);
        py::dict buildBattleDecision();

        bool connectedClient0 = false;
        bool connectedClient1 = false;

        std::atomic<bool> _shutdown = false;

        // This var is set in getAction (call from VCMI) instead of throwing
        // directly, as throws are not handled well in that case
        std::string _error;

        std::atomic<ConnectorState> connstate = ConnectorState::NEW;
        std::deque<std::string> logs;

        const int maxlogs;
        const int bootTimeout;
        const int vcmiTimeout;
        const int userTimeout;
        const std::string red;
        const std::string blue;
        const std::string redModel;
        const std::string blueModel;
        const ML::InitArgs initargs;

        std::thread vcmithread;
        MMAI::Schema::IModel* leftModel = nullptr;
        MMAI::Schema::IModel* rightModel = nullptr;
        int action = -666;
        const MMAI::Schema::IState * state = nullptr;

        py::dict buildObsDict(const MMAI::Schema::IState * s);
        MMAI::Schema::Action getAction(const MMAI::Schema::IState * s, int side);
        MMAI::Schema::Action getActionDummy(MMAI::Schema::IState);
        const MMAI::Schema::V16::ISupplementaryData* extractSupplementaryData(const MMAI::Schema::IState *s);

        // essentially, all of .reset(), .render() and .step() are a form of getState
        ReturnCode getState(const char* funcname, int side, int action, std::optional<uint64_t> id = {});

        // XXX: cond_wait without a predicate is prone to race conditions
        // int cond_wait(
        //     const char* func,
        //     int id,
        //     std::condition_variable &cond,
        //     std::unique_lock<std::mutex> &l,
        //     int timeoutSeconds  // -1 = no timeout
        // );

        ReturnCode cond_wait(
            const char* func,
            int id,
            std::condition_variable &cond,
            std::unique_lock<std::mutex> &l,
            int timeoutSeconds, // -1 = no timeout
            std::function<bool()> &pred
        );

        ReturnCode _cond_wait(
            const char* func,
            int id,
            std::condition_variable &cond,
            std::unique_lock<std::mutex> &l,
            int timeoutSeconds, // -1 = no timeout
            std::function<bool()> &checker
        );

        void maybeThrowError();
        void log(std::string funcname, std::string msg);

        // void signal_handler(int signal);
    public:
        Connector(
            int maxlogs,
            int bootTimeout,
            int vcmiTimeout,
            int userTimeout,
            const std::string & red,
            const std::string & redModel,
            const std::string & blue,
            const std::string & blueModel,

            const std::string & mapname,
            int seed,
            int randomHeroes,
            int randomObstacles,
            int townChance,
            int warmachineChance,
            bool useCreatureSpells,
            bool mirrorArmies,
            bool randomArmies,
            int randomArmyValueMin,
            int randomArmyValueMax,
            int randomArmyTargetVar,
            float leftTargetMod,
            float rightTargetMod,
            int leftUniformChance,
            int rightUniformChance,
            const std::string & leftWhitelist,
            const std::string & rightWhitelist,
            int tightFormationChance,
            int creatureBankChance,
            int randomTerrainChance,
            bool leftVip,
            bool rightVip,
            bool leftHar,
            bool rightHar,
            const std::string & battlefieldPattern,
            int manaMin,
            int manaMax,
            int randomPrimarySkills,
            int swapSides,
            const std::string & loglevelGlobal,
            const std::string & loglevelAI,
            const std::string & loglevelNetwork,
            const std::string & loglevelStats,
            const std::string & statsMode,
            const std::string & statsStorage,
            int statsPersistFreq)
        : maxlogs(maxlogs)
        , bootTimeout(bootTimeout)
        , vcmiTimeout(vcmiTimeout)
        , userTimeout(userTimeout)
        , red(red)
        , redModel(redModel)
        , blue(blue)
        , blueModel(blueModel)
        , initargs(ML::InitArgs{
            .temperature=0,
            .mapname=mapname,
            .maxBattles=0,
            .seed=seed,
            .randomHeroes=randomHeroes,
            .randomObstacles=randomObstacles,
            .townChance=townChance,
            .warmachineChance=warmachineChance,
            .useCreatureSpells=useCreatureSpells,
            .mirrorArmies=mirrorArmies,
            .randomArmies=randomArmies,
            .randomArmyValueMin=randomArmyValueMin,
            .randomArmyValueMax=randomArmyValueMax,
            .randomArmyTargetVar=randomArmyTargetVar,
            .leftTargetMod=leftTargetMod,
            .rightTargetMod=rightTargetMod,
            .leftUniformChance=leftUniformChance,
            .rightUniformChance=rightUniformChance,
            .leftWhitelist=leftWhitelist,
            .rightWhitelist=rightWhitelist,
            .tightFormationChance=tightFormationChance,
            .creatureBankChance=creatureBankChance,
            .randomTerrainChance=randomTerrainChance,
            .leftVip=leftVip,
            .rightVip=rightVip,
            .leftHar=leftHar,
            .rightHar=rightHar,
            .battlefieldPattern=battlefieldPattern,
            .manaMin=manaMin,
            .manaMax=manaMax,
            .randomPrimarySkills=randomPrimarySkills,
            .swapSides=swapSides,
            .loglevelGlobal=loglevelGlobal,
            .loglevelAI=loglevelAI,
            .loglevelNetwork=loglevelNetwork,
            .loglevelStats=loglevelStats,
            .statsMode=statsMode,
            .statsStorage=statsStorage,
            .statsTimeout=60000,
            .statsPersistFreq=statsPersistFreq,
            .headless=true,
        })
        {
        };


        // Observation structure (step(), reset()):
        // {
        //      "nodes": {
        //          "Hex":  [[...], [...], ...],    // shape (num_nodes, D)
        //          "Unit": [[...], [...], ...],    // shape (num_nodes, D)
        //          ...
        //      },
        //      "edges": {
        //          ("Hex", "Adjacent", "Hex"): {
        //              "index": [                      // shape (2, num_edges)
        //                  [srcId0, srcId1, ...],
        //                  [dstId0, dstId1, ...]
        //              ],
        //              "attrs": [[...], [...], ...],   // shape (num_edges, D)
        //          },
        //          ...
        //      }
        // }
        const py::dict obs;

        // timeouts are in seconds
        void start();
        std::tuple<int, const py::dict> connect(int side);
        std::tuple<int, const py::dict> reset(int side);
        std::tuple<int, const py::dict> step(int side, MMAI::Schema::Action a);
        ServerCheckpoint captureServerCheckpoint(int side);
        DecisionCheckpoint checkpoint(int side);
        py::dict restore(int side, const DecisionCheckpoint & checkpoint, bool finish);
        py::dict connectBattle();
        py::dict stepBattle(uint64_t id, MMAI::Schema::Action action);
        DecisionCheckpoint checkpointBattle(uint64_t id);
        py::dict restoreBattle(const DecisionCheckpoint & checkpoint, bool finish);
        py::dict resetBattle();
        std::string renderBattle(uint64_t id);
        std::tuple<int, const std::string> render(int side);
        void shutdown();
        std::vector<std::string> getLogs();

        virtual int version() { return 16; };
        virtual ~Connector() = default;
    };
}
