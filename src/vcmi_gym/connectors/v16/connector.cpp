#include <pybind11/pybind11.h>
#include <pybind11/detail/common.h>
#include <pybind11/stl.h>

#include "threadconnector.h"

namespace Connector::V16 {
    namespace py = pybind11;

    PYBIND11_MODULE(connector_v16, m) {
        py::class_<Thread::ServerCheckpoint>(m, "ServerCheckpoint");
        py::class_<Thread::DecisionCheckpoint>(m, "DecisionCheckpoint");
        py::class_<Thread::Connector, std::unique_ptr<Thread::Connector>>(m, "ThreadConnector")
            .def(py::init<
                int,                    // maxlogs
                int,                    // bootTimeout
                int,                    // vcmiTimeout
                int,                    // userTimeout
                const std::string &,    // red
                const std::string &,    // redModel
                const std::string &,    // blue
                const std::string &,    // blueModel

                const std::string &,    // mapname
                int,                    // seed
                int,                    // randomHeroes
                int,                    // randomObstacles
                int,                    // townChance
                int,                    // warmachineChance
                bool,                   // useCreatureSpells
                bool,                   // mirrorArmies
                bool,                   // randomArmies
                int,                    // randomArmyValueMin
                int,                    // randomArmyValueMax
                int,                    // randomArmyTargetVar
                float,                  // leftTargetMod
                float,                  // rightTargetMod
                int,                    // leftUniformChance
                int,                    // rightUniformChance
                const std::string &,    // leftWhitelist
                const std::string &,    // rightWhitelist
                int,                    // tightFormationChance
                int,                    // creatureBankChance
                int,                    // randomTerrainChance
                bool,                   // leftVip
                bool,                   // rightVip
                bool,                   // leftHar
                bool,                   // rightHar
                const std::string &,    // battlefieldPattern
                int,                    // manaMin
                int,                    // manaMax
                int,                    // randomPrimarySkills
                int,                    // swapSides
                const std::string &,    // loglevelGlobal
                const std::string &,    // loglevelAI
                const std::string &,    // loglevelNetwork
                const std::string &,    // loglevelStats
                const std::string &,    // statsMode
                const std::string &,    // statsStorage
                int                     // statsPersistFreq
            >(),
                py::arg("maxlogs"),
                py::arg("bootTimeout"),
                py::arg("vcmiTimeout"),
                py::arg("userTimeout"),
                py::arg("red"),
                py::arg("redModel"),
                py::arg("blue"),
                py::arg("blueModel"),
                py::arg("mapname"),
                py::arg("seed"),
                py::arg("randomHeroes"),
                py::arg("randomObstacles"),
                py::arg("townChance"),
                py::arg("warmachineChance"),
                py::arg("useCreatureSpells"),
                py::arg("mirrorArmies"),
                py::arg("randomArmies"),
                py::arg("randomArmyValueMin"),
                py::arg("randomArmyValueMax"),
                py::arg("randomArmyTargetVar"),
                py::arg("leftTargetMod"),
                py::arg("rightTargetMod"),
                py::arg("leftUniformChance"),
                py::arg("rightUniformChance"),
                py::arg("leftWhitelist"),
                py::arg("rightWhitelist"),
                py::arg("tightFormationChance"),
                py::arg("creatureBankChance"),
                py::arg("randomTerrainChance"),
                py::arg("leftVip"),
                py::arg("rightVip"),
                py::arg("leftHar"),
                py::arg("rightHar"),
                py::arg("battlefieldPattern"),
                py::arg("manaMin"),
                py::arg("manaMax"),
                py::arg("randomPrimarySkills"),
                py::arg("swapSides"),
                py::arg("loglevelGlobal"),
                py::arg("loglevelAI"),
                py::arg("loglevelNetwork"),
                py::arg("loglevelStats"),
                py::arg("statsMode"),
                py::arg("statsStorage"),
                py::arg("statsPersistFreq")
            )
            .def("shutdown", &Thread::Connector::shutdown)
            .def("start", &Thread::Connector::start)
            .def("reset", &Thread::Connector::reset)
            .def("connect", &Thread::Connector::connect)
            .def("step", &Thread::Connector::step)
            .def("capture_server_checkpoint", &Thread::Connector::captureServerCheckpoint)
            .def("checkpoint", &Thread::Connector::checkpoint)
            .def("restore", &Thread::Connector::restore, py::arg("side"), py::arg("checkpoint"), py::arg("finish") = false)
            .def("connect_battle", &Thread::Connector::connectBattle)
            .def("step_battle", &Thread::Connector::stepBattle)
            .def("checkpoint_battle", &Thread::Connector::checkpointBattle)
            .def("restore_battle", &Thread::Connector::restoreBattle, py::arg("checkpoint"), py::arg("finish") = false)
            .def("reset_battle", &Thread::Connector::resetBattle)
            .def("render_battle", &Thread::Connector::renderBattle)
            .def("render", &Thread::Connector::render)
            .def("getLogs", &Thread::Connector::getLogs);

        py::register_exception<Thread::VCMIConnectorException>(m, "PyThreadVCMIConnectorException");

    }

}
