#pragma once

#include "schema/v16/graph.h"
#include "schema/v16/types.h"

namespace Connector::V16::Names {
    namespace S16 = MMAI::Schema::V16;

    std::string CombatResult(S16::CombatResult cr);
    std::string ActionType(S16::ActionType at);

    std::string Encoding(S16::Encoding e);

    std::string Attr(S16::Graph::NodeAttributes::Global a);
    std::string Attr(S16::Graph::NodeAttributes::Player a);
    std::string Attr(S16::Graph::NodeAttributes::Unit a);
    std::string Attr(S16::Graph::NodeAttributes::Hex a);
    std::string Attr(S16::Graph::NodeAttributes::Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Global_To_Player a);
    std::string Attr(S16::Graph::EdgeAttributes::Player_To_Global a);
    std::string Attr(S16::Graph::EdgeAttributes::Global_To_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_To_Global a);
    std::string Attr(S16::Graph::EdgeAttributes::Global_To_Hex a);
    std::string Attr(S16::Graph::EdgeAttributes::Hex_To_Global a);
    std::string Attr(S16::Graph::EdgeAttributes::Global_To_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Player_Owns_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_OwnedBy_Player a);
    std::string Attr(S16::Graph::EdgeAttributes::Hex_Adjacent_Hex a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_ActsBefore_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_MeleeDmg_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_ShootDmg_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_Blocks_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_Occupies_Hex a);
    std::string Attr(S16::Graph::EdgeAttributes::Hex_OccupiedBy_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Action_By_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_Has_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Action_EndsAt_Hex a);
    std::string Attr(S16::Graph::EdgeAttributes::Hex_IsEndOf_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Action_Blocks_Unit a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_BlockedBy_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_BecomesMeleeThreatAfter_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_BecomesShootThreatAfter_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_IsMeleedBy_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_IsShotBy_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_BecomesMeleeTargetAfter_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Unit_BecomesShootTargetAfter_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Hex_BecomesMeleeTargetAfter_Action a);
    std::string Attr(S16::Graph::EdgeAttributes::Hex_BecomesShootTargetAfter_Action a);
    static_assert(static_cast<int>(S16::Graph::ElementType::_count) == 35);
}
