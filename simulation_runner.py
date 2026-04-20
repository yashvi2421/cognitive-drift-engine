from cognitive_drift_engine import CognitiveDriftEngine
from typing import List, Optional, Dict
import numpy as np

import cognitive_drift_engine



class SimulationRunner:
    """
    High-level controller for running cognitive drift simulations,
    including multi-agent setups.
    """

    def __init__(self, num_agents: int = 1, **engine_kwargs):
        self.num_agents = num_agents
        self.agents: List[cognitive_drift_engine.CognitiveDriftEngine] = [
    cognitive_drift_engine.CognitiveDriftEngine(**engine_kwargs) for _ in range(num_agents)
]


    def run(
        self,
        steps: int,
        global_stimuli: Optional[Dict[int, np.ndarray]] = None,
        inter_agent_influence: float = 0.05
    ) -> List[np.ndarray]:
        """
        Run multi-agent simulation with optional cross influence.
        """
        for step_idx in range(steps):
            # compute group mean for interaction
            group_mean = np.mean([a.get_state() for a in self.agents], axis=0)
            for agent in self.agents:
                stimulus = None
                if global_stimuli and step_idx in global_stimuli:
                    stimulus = global_stimuli[step_idx]
                # agents influence each other’s states slightly
                influence = inter_agent_influence * (group_mean - agent.get_state())
                agent.step(stimulus_vector=(stimulus + influence) if stimulus is not None else influence)
        return [a.get_history() for a in self.agents]
