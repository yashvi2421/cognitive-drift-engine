import numpy as np
from typing import List, Dict, Optional


class CognitiveDriftEngine:
    """
    Simulates the evolution of an AI agent’s internal cognitive state vector over time.

    The state vector drifts due to:
        - Random stochastic noise
        - Directional bias (fixed vector)
        - Memory decay
        - External stimuli
        - Optional attention weighting and nonlinear drift

    Attributes:
        dimensions: Number of dimensions in cognitive space
        drift_rate: Random noise magnitude
        bias_strength: Scaling for directional bias
        memory_decay: Forgetting rate (0–1)
        stimulus_impact: Scaling for stimuli
        state: Current cognitive vector
        bias_vector: Persistent directional vector
        attention_weights: Importance weighting per dimension
        history: List of past states
        nonlinear: Apply nonlinear drift (tanh)
    """

    def __init__(
        self,
        dimensions: int = 8,
        drift_rate: float = 0.05,
        bias_strength: float = 0.02,
        memory_decay: float = 0.99,
        stimulus_impact: float = 0.1,
        enable_attention: bool = True,
        nonlinear: bool = False,
        seed: Optional[int] = None,
    ):
        self.dimensions = dimensions
        self.drift_rate = drift_rate
        self.bias_strength = bias_strength
        self.memory_decay = memory_decay
        self.stimulus_impact = stimulus_impact
        self.enable_attention = enable_attention
        self.nonlinear = nonlinear

        if seed is not None:
            np.random.seed(seed)

        # Initialize state randomly
        self.state = np.random.randn(self.dimensions)
        self.state /= np.linalg.norm(self.state)

        # Random bias vector (agent’s long-term tendency)
        self.bias_vector = np.random.randn(self.dimensions)
        self.bias_vector /= np.linalg.norm(self.bias_vector)

        # Optional attention weights per dimension
        self.attention_weights = (
            np.abs(np.random.randn(self.dimensions))
            if enable_attention else np.ones(self.dimensions)
        )
        self.attention_weights /= np.sum(self.attention_weights)

        self.history: List[np.ndarray] = [self.state.copy()]

    # ---- internal modifiers ---- #

    def apply_drift(self) -> None:
        """Apply stochastic random drift."""
        noise = np.random.randn(self.dimensions) * self.drift_rate
        if self.nonlinear:
            noise = np.tanh(noise)  # nonlinear random behavior
        self.state += noise

    def apply_bias(self) -> None:
        """Move slightly toward the bias vector."""
        self.state += self.bias_strength * self.bias_vector

    def apply_memory_decay(self) -> None:
        """Apply memory decay to reduce influence of old state components."""
        self.state *= self.memory_decay

    def apply_stimulus(self, stimulus_vector: np.ndarray) -> None:
        """Apply an external influence such as environment input."""
        if stimulus_vector.shape[0] != self.dimensions:
            raise ValueError("Stimulus vector dimensionality mismatch.")
        self.state += self.stimulus_impact * stimulus_vector

    def normalize_state(self) -> None:
        """Normalize by attention weights and overall vector magnitude."""
        weighted_state = self.state * self.attention_weights
        norm = np.linalg.norm(weighted_state)
        if norm > 0:
            self.state = weighted_state / norm

    # ---- simulation ---- #

    def step(self, stimulus_vector: Optional[np.ndarray] = None) -> np.ndarray:
        """Perform one simulation step."""
        self.apply_memory_decay()
        self.apply_drift()
        self.apply_bias()
        if stimulus_vector is not None:
            self.apply_stimulus(stimulus_vector)
        self.normalize_state()

        self.history.append(self.state.copy())
        return self.state

    def run(
        self,
        steps: int,
        stimuli_schedule: Optional[Dict[int, np.ndarray]] = None
    ) -> List[np.ndarray]:
        """
        Run simulation for a number of steps.

        Args:
            steps: number of time steps
            stimuli_schedule: time-indexed dictionary of stimuli vectors
        """
        for t in range(steps):
            stimulus = None
            if stimuli_schedule and t in stimuli_schedule:
                stimulus = stimuli_schedule[t]
            self.step(stimulus)
        return self.history

    # ---- I/O ---- #

    def get_state(self) -> np.ndarray:
        return self.state.copy()

    def get_history(self) -> np.ndarray:
        return np.array(self.history)
