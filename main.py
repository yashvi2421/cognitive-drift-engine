import argparse
import numpy as np
from simulation_runner import SimulationRunner
from visualizer import plot_state_history, compare_agents_histories
from io_utils import export_to_csv, save_pickle


def main():
    parser = argparse.ArgumentParser(description="Run Cognitive Drift Engine Simulation")
    parser.add_argument("--steps", type=int, default=100, help="Number of time steps")
    parser.add_argument("--dims", type=int, default=6, help="Dimensionality of cognitive state")
    parser.add_argument("--agents", type=int, default=2, help="Number of agents to simulate")
    parser.add_argument("--nonlinear", action="store_true", help="Enable nonlinear drift")
    args = parser.parse_args()

    # Create a stimulus schedule
    stimulus_vec = np.random.randn(args.dims)
    stimulus_vec /= np.linalg.norm(stimulus_vec)
    stimuli_schedule = {20: stimulus_vec, 60: -stimulus_vec}

    sim = SimulationRunner(
        num_agents=args.agents,
        dimensions=args.dims,
        nonlinear=args.nonlinear,
        seed=42
    )

    histories = sim.run(steps=args.steps, global_stimuli=stimuli_schedule)

    # Visualization
    compare_agents_histories(histories)
    for idx, hist in enumerate(histories):
        plot_state_history(hist, title=f"Agent {idx+1} Cognitive Drift")

        # Save outputs
        export_to_csv(hist, f"results/agent_{idx+1}_history.csv")
        save_pickle(hist, f"results/agent_{idx+1}_history.pkl")


if __name__ == "__main__":
    main()
