from pathlib import Path
import argparse

from src.experiment_runner import (
    prepare_experiment_data,
    execute_regression,
    execute_classification,
    execute_clustering,
    execute_neural_networks,
    execute_comparative_evaluation
)
from src.interactive_menu import run_interactive_menu

def parse_arguments():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="NGSIM Driving Behavior Predictor")

    parser.add_argument("--regression", action="store_true", help="Run regression experiments")
    parser.add_argument("--classification", action="store_true", help="Run classification experiments")
    parser.add_argument("--clustering", action="store_true", help="Run clustering experiments")
    parser.add_argument("--neural-networks", action="store_true", help="Run neural network experiments")
    parser.add_argument("--compare", action="store_true", help="Run comparative evaluation using saved experimental results")
    parser.add_argument("--all", action="store_true", help="Run all experiments and comparative evaluation")

    return parser.parse_args()


def main():
    """Coordinate project execution based on command-line arguments."""

    args = parse_arguments()

    project_root = Path(__file__).resolve().parent
    results_dir = project_root / "results"
    visualizations_dir = project_root / "visualizations"

    # Launch interactive menu if no CLI arguments are provided
    if not any([args.regression, args.classification, args.clustering, args.neural_networks, args.compare, args.all]):
        run_interactive_menu(project_root)
        return

    # Run standalone comparative evaluation
    if args.compare and not any([args.regression, args.classification, args.clustering, args.neural_networks, args.all]):
        execute_comparative_evaluation(results_dir, visualizations_dir)
        return

    # Prepare the dataset once
    train_df, test_df = prepare_experiment_data(project_root)

    # Execute selected experiments
    if args.regression or args.all:
        execute_regression(train_df, test_df, results_dir, visualizations_dir)

    if args.classification or args.all:
        execute_classification(train_df, test_df, results_dir, visualizations_dir)

    if args.clustering or args.all:
        execute_clustering(train_df, test_df, results_dir, visualizations_dir)

    if args.neural_networks or args.all:
        execute_neural_networks(train_df, test_df, results_dir, visualizations_dir)

    if args.compare or args.all:
        execute_comparative_evaluation(results_dir, visualizations_dir)


if __name__ == "__main__":
    main()