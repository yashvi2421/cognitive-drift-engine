import matplotlib.pyplot as plt
import numpy as np
from typing import List


def plot_state_history(history: np.ndarray, title: str = "Cognitive Drift"):
    """Plot each dimension’s evolution over time."""
    time_steps = history.shape[0]
    dims = history.shape[1]

    plt.figure(figsize=(10, 6))
    for i in range(dims):
        plt.plot(range(time_steps), history[:, i], label=f"Dim {i+1}")
    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("State Value")
    plt.legend()
    plt.tight_layout()
    plt.show()


def compare_agents_histories(histories: List[np.ndarray]):
    """Plot comparison across multiple agents."""
    plt.figure(figsize=(10, 6))
    for i, hist in enumerate(histories):
        plt.plot(hist[:, 0], label=f"Agent {i+1} - Dim1")
    plt.title("Agent Cognitive Drift (Dimension 1)")
    plt.xlabel("Time Step")
    plt.ylabel("State[0]")
    plt.legend()
    plt.show()
