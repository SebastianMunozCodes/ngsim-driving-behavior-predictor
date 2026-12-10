from pathlib import Path
import pandas as pd

from src.experiment_runner import(
    prepare_experiment_data, 
    execute_regression, 
    execute_classification, 
    execute_clustering, 
    execute_neural_networks, 
    execute_comparative_evaluation
)

def display_menu():
    """Display the available interactive menu options."""

    print("\n" + "=" * 80)
    print("NGSIM DRIVING BEHAVIOR PREDICTOR".center(80))
    print("Vehicle Speed Prediction and Lane Change Classification".center(80))
    print("=" * 80)

    print("\n1. Run Regression Experiments")
    print("2. Run Classification Experiments")
    print("3. Run Clustering Experiments")
    print("4. Run Neural Network Experiments")
    print("5. Run Comparative Evaluation")
    print("6. Run All Experiments")
    print("7. View Saved Experimental Results")
    print("0. Exit")

    print("\n" + "=" * 80)

def get_menu_choice():
    """Request and validate the user's menu selection."""

    valid_choices = {"0", "1", "2", "3", "4", "5", "6", "7"}

    while True:
        choice = input("Enter your choice: ").strip()

        if choice in valid_choices:
            return choice

        print("Invalid selection. Please enter a number between 0 and 7.")

def view_saved_results(results_dir: Path, completed_experiments: set):
    """Display results from experiments completed during the current session."""

    result_files = {
        "1": ("Regression Results", "regression/regression_results.csv", "regression"),
        "2": ("Classification Results", "classification/classification_results.csv", "classification"),
        "3": ("Clustering Algorithm Comparison", "clustering/clustering_algorithm_comparison.csv", "clustering"),
        "4": ("Cluster-Enhanced Classification Results", "clustering/cluster_classification_results.csv", "clustering"),
        "5": ("Neural Network Regression Results", "neural_networks/neural_regression_results.csv", "neural_networks"),
        "6": ("Neural Network Classification Results", "neural_networks/neural_classification_results.csv", "neural_networks"),
        "7": ("Overall Regression Comparison", "comparative/overall_regression_comparison.csv", "comparative"),
        "8": ("Overall Classification Comparison", "comparative/overall_classification_comparison.csv", "comparative"),
        "9": ("Regression Traffic Ablation", "comparative/regression_traffic_ablation.csv", "comparative"),
        "10": ("Classification Traffic Ablation", "comparative/classification_traffic_ablation.csv", "comparative"),
        "11": ("Cluster Feature Ablation", "comparative/cluster_feature_ablation.csv", "comparative"),
        "12": ("Clustering Summary", "comparative/clustering_summary.csv", "comparative")
    }

    if not completed_experiments:
        print("\nNo experiments have been completed during this session.")
        print("Please run an experiment before viewing results.")
        return

    while True:
        print("\n" + "=" * 80)
        print("SAVED EXPERIMENTAL RESULTS".center(80))
        print("=" * 80)

        for choice, (name, _, experiment) in result_files.items():
            status = "Available" if experiment in completed_experiments else "Not Run"
            print(f"{choice}. {name} [{status}]")

        print("0. Return to Main Menu")

        choice = input("\nEnter your choice: ").strip()

        if choice == "0":
            return

        if choice not in result_files:
            print("Invalid selection. Please enter a number between 0 and 12.")
            continue

        name, filename, experiment = result_files[choice]

        if experiment not in completed_experiments:
            print("\nPlease complete the corresponding experiment first.")
            continue

        file_path = results_dir / filename

        if not file_path.exists():
            print(f"\nResults file not found: {filename}")
            continue

        results_df = pd.read_csv(file_path)

        print("\n" + "=" * 80)
        print(name.upper())
        print("=" * 80)
        print(results_df.to_string(index=False))

        input("\nPress Enter to continue...")

def run_interactive_menu(project_root: Path):
    """Run the interactive experiment selection menu."""

    results_dir = project_root / "results"
    visualizations_dir = project_root / "visualizations"

    dataset = None
    completed_experiments: set[str] = set()

    experiments = {
        "1": ("regression", execute_regression),
        "2": ("classification", execute_classification),
        "3": ("clustering", execute_clustering),
        "4": ("neural_networks", execute_neural_networks)
    }

    required_experiments = {"regression", "classification", "clustering", "neural_networks"}

    while True:
        try:
            display_menu()
            choice = get_menu_choice()

            # Exit program
            if choice == "0":
                print("\nExiting NGSIM Driving Behavior Predictor.")
                return

            # View completed experimental results
            if choice == "7":
                view_saved_results(results_dir, completed_experiments)
                continue

            # Run comparative evaluation
            if choice == "5":
                missing_experiments = required_experiments - completed_experiments

                if missing_experiments:
                    print("\nComplete the following experiments first:")

                    for experiment in sorted(missing_experiments):
                        print("-", experiment.replace("_", " ").title())

                    continue

                completed_experiments.discard("comparative")
                execute_comparative_evaluation(results_dir, visualizations_dir)
                completed_experiments.add("comparative")

            # Run individual experiments or all experiments
            else:
                # Prepare the dataset only once per session
                if dataset is None:
                    dataset = prepare_experiment_data(project_root)
                else:
                    print("\nReusing prepared dataset from the current session.")

                train_df, test_df = dataset

                selected_experiments = experiments.values() if choice == "6" else [experiments[choice]]

                for experiment_name, execute_function in selected_experiments:
                    completed_experiments.discard(experiment_name)
                    completed_experiments.discard("comparative")

                    execute_function(train_df, test_df, results_dir, visualizations_dir)
                    completed_experiments.add(experiment_name)

                # Run comparative evaluation after all experiments
                if choice == "6":
                    execute_comparative_evaluation(results_dir, visualizations_dir)
                    completed_experiments.add("comparative")

            input("\nPress Enter to return to the main menu...")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting NGSIM Driving Behavior Predictor.")
            return