#pragma once

#include "schema/v17/graph.h"
#include "schema/v17/types.h"

namespace Connector::V17::Names {
    namespace S17 = MMAI::Schema::V17;

    std::string CombatResult(S17::CombatResult cr);
    std::string ActionType(S17::ActionType at);

    std::string Encoding(S17::Encoding e);

    std::string Attr(S17::Graph::NodeAttributes::Global a);
    std::string Attr(S17::Graph::NodeAttributes::Player a);
    std::string Attr(S17::Graph::NodeAttributes::Unit a);
    std::string Attr(S17::Graph::NodeAttributes::Hex a);
    std::string Attr(S17::Graph::NodeAttributes::Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Global_To_Player a);
    std::string Attr(S17::Graph::EdgeAttributes::Player_To_Global a);
    std::string Attr(S17::Graph::EdgeAttributes::Global_To_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_To_Global a);
    std::string Attr(S17::Graph::EdgeAttributes::Global_To_Hex a);
    std::string Attr(S17::Graph::EdgeAttributes::Hex_To_Global a);
    std::string Attr(S17::Graph::EdgeAttributes::Global_To_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Player_Owns_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_OwnedBy_Player a);
    std::string Attr(S17::Graph::EdgeAttributes::Hex_Adjacent_Hex a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_ActsBefore_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_MeleeDmg_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_ShootDmg_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_Blocks_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_Occupies_Hex a);
    std::string Attr(S17::Graph::EdgeAttributes::Hex_OccupiedBy_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Action_By_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_Has_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Action_EndsAt_Hex a);
    std::string Attr(S17::Graph::EdgeAttributes::Hex_IsEndOf_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Action_Blocks_Unit a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_BlockedBy_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_BecomesMeleeThreatAfter_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_BecomesShootThreatAfter_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_IsMeleedBy_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_IsShotBy_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_BecomesMeleeTargetAfter_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Unit_BecomesShootTargetAfter_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Hex_BecomesMeleeTargetAfter_Action a);
    std::string Attr(S17::Graph::EdgeAttributes::Hex_BecomesShootTargetAfter_Action a);
    static_assert(static_cast<int>(S17::Graph::ElementType::_count) == 35);
}
