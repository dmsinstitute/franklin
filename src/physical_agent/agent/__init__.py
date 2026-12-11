"""Deterministic, bounded planning and design policies.

The agent package proposes operation orders and parametric designs.  It never
marks its own work as verified; :mod:`physical_agent.workflow` delegates that
decision to deterministic core and adapter checks.
"""

from physical_agent.agent.aerial_policy import AerialPolicy, AerialProposal
from physical_agent.agent.critic import RepairNotApplicable, repair_inaccessible_fastener
from physical_agent.agent.loop import (
    DesignPolicy,
    LoopRevision,
    LoopSession,
    VerificationResult,
    run_design_session,
)
from physical_agent.agent.design import (
    DesignFinding,
    DesignGoal,
    DesignParameters,
    DesignProposal,
    DesignRevision,
    DesignSession,
    propose_planar_arm,
    repair_unreachable_by_lengthening,
)
from physical_agent.agent.models import (
    CriticDecision,
    CriticFinding,
    PlanCandidate,
    RepairStrategy,
)
from physical_agent.agent.planner import create_candidate, operation_identifier
from physical_agent.agent.session_loop import run_planar_arm_design_session

__all__ = [
    "AerialPolicy",
    "AerialProposal",
    "CriticDecision",
    "CriticFinding",
    "DesignPolicy",
    "DesignFinding",
    "DesignGoal",
    "DesignParameters",
    "DesignProposal",
    "DesignRevision",
    "DesignSession",
    "LoopRevision",
    "LoopSession",
    "PlanCandidate",
    "RepairNotApplicable",
    "RepairStrategy",
    "VerificationResult",
    "create_candidate",
    "run_design_session",
    "operation_identifier",
    "propose_planar_arm",
    "repair_inaccessible_fastener",
    "repair_unreachable_by_lengthening",
    "run_planar_arm_design_session",
]
