import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO

from src.interactive_menu import get_menu_choice, view_saved_results, run_interactive_menu


class TestInteractiveMenu(unittest.TestCase):

    def setUp(self):
        self.project_root = Path.cwd()
        self.output = StringIO()

    def test_valid_menu_choice(self):
        with patch("builtins.input", return_value="1"):
            self.assertEqual(get_menu_choice(), "1")

    def test_invalid_menu_choice(self):
        with patch("builtins.input", side_effect=["9", "abc", "2"]), redirect_stdout(self.output):
            self.assertEqual(get_menu_choice(), "2")

        self.assertIn("Invalid selection", self.output.getvalue())

    def test_results_before_experiments(self):
        with redirect_stdout(self.output):
            view_saved_results(self.project_root / "results", set())

        self.assertIn("No experiments have been completed", self.output.getvalue())

    def test_unavailable_experiment_results(self):
        with patch("builtins.input", side_effect=["2", "0"]), redirect_stdout(self.output):
            view_saved_results(self.project_root / "results", {"regression"})

        self.assertIn("Please complete the corresponding experiment first", self.output.getvalue())

    def test_missing_results_file(self):
        with TemporaryDirectory() as directory:
            with patch("builtins.input", side_effect=["1", "0"]), redirect_stdout(self.output):
                view_saved_results(Path(directory), {"regression"})

        self.assertIn("Results file not found", self.output.getvalue())

    def test_menu_exit(self):
        with patch("builtins.input", return_value="0"), redirect_stdout(self.output):
            run_interactive_menu(self.project_root)

        self.assertIn("Exiting NGSIM Driving Behavior Predictor", self.output.getvalue())

    def test_comparative_prerequisites(self):
        with patch("builtins.input", side_effect=["5", "0"]), patch("src.interactive_menu.execute_comparative_evaluation") as mock_compare, redirect_stdout(self.output):
            run_interactive_menu(self.project_root)

        mock_compare.assert_not_called()

        self.assertIn("Complete the following experiments first", self.output.getvalue())

        for experiment in ["Regression", "Classification", "Clustering", "Neural Networks"]:
            self.assertIn(experiment, self.output.getvalue())

    def test_dataset_caching(self):
        train_df = MagicMock()
        test_df = MagicMock()

        with patch("builtins.input", side_effect=["1", "", "2", "", "0"]), patch("src.interactive_menu.prepare_experiment_data", return_value=(train_df, test_df)) as mock_prepare, patch("src.interactive_menu.execute_regression") as mock_regression, patch("src.interactive_menu.execute_classification") as mock_classification, redirect_stdout(self.output):
            run_interactive_menu(self.project_root)

        mock_prepare.assert_called_once_with(self.project_root)

        mock_regression.assert_called_once_with(train_df, test_df, self.project_root / "results", self.project_root / "visualizations")
        mock_classification.assert_called_once_with(train_df, test_df, self.project_root / "results", self.project_root / "visualizations")

        self.assertIn("Reusing prepared dataset", self.output.getvalue())

    def test_session_completion_tracking(self):
        completed_snapshots = []

        def capture_results(results_dir, completed_experiments):
            completed_snapshots.append(completed_experiments.copy())

        with patch("builtins.input", side_effect=["7", "1", "", "7", "2", "", "7", "0"]), patch("src.interactive_menu.prepare_experiment_data", return_value=(MagicMock(), MagicMock())), patch("src.interactive_menu.execute_regression"), patch("src.interactive_menu.execute_classification"), patch("src.interactive_menu.view_saved_results", side_effect=capture_results), redirect_stdout(self.output):
            run_interactive_menu(self.project_root)

        self.assertEqual(completed_snapshots, [set(), {"regression"}, {"regression", "classification"}])

    def test_run_all_experiments(self):
        train_df = MagicMock()
        test_df = MagicMock()

        with patch("builtins.input", side_effect=["6", "", "0"]), patch("src.interactive_menu.prepare_experiment_data", return_value=(train_df, test_df)) as mock_prepare, patch("src.interactive_menu.execute_regression") as mock_regression, patch("src.interactive_menu.execute_classification") as mock_classification, patch("src.interactive_menu.execute_clustering") as mock_clustering, patch("src.interactive_menu.execute_neural_networks") as mock_neural, patch("src.interactive_menu.execute_comparative_evaluation") as mock_compare, redirect_stdout(self.output):
            execution_order = MagicMock()

            execution_order.attach_mock(mock_regression, "regression")
            execution_order.attach_mock(mock_classification, "classification")
            execution_order.attach_mock(mock_clustering, "clustering")
            execution_order.attach_mock(mock_neural, "neural_networks")
            execution_order.attach_mock(mock_compare, "comparative")

            run_interactive_menu(self.project_root)

        mock_prepare.assert_called_once()

        for experiment in [mock_regression, mock_classification, mock_clustering, mock_neural]:
            experiment.assert_called_once_with(train_df, test_df, self.project_root / "results", self.project_root / "visualizations")

        mock_compare.assert_called_once_with(self.project_root / "results", self.project_root / "visualizations")

        self.assertEqual([call[0] for call in execution_order.mock_calls], ["regression", "classification", "clustering", "neural_networks", "comparative"])

    def test_comparative_invalidation(self):
        completed_snapshots = []

        def capture_results(results_dir, completed_experiments):
            completed_snapshots.append(completed_experiments.copy())

        with patch("builtins.input", side_effect=["6", "", "7", "1", "", "7", "5", "", "7", "0"]), patch("src.interactive_menu.prepare_experiment_data", return_value=(MagicMock(), MagicMock())), patch("src.interactive_menu.execute_regression"), patch("src.interactive_menu.execute_classification"), patch("src.interactive_menu.execute_clustering"), patch("src.interactive_menu.execute_neural_networks"), patch("src.interactive_menu.execute_comparative_evaluation") as mock_compare, patch("src.interactive_menu.view_saved_results", side_effect=capture_results), redirect_stdout(self.output):
            run_interactive_menu(self.project_root)

        self.assertIn("comparative", completed_snapshots[0])
        self.assertNotIn("comparative", completed_snapshots[1])
        self.assertIn("comparative", completed_snapshots[2])
        self.assertEqual(mock_compare.call_count, 2)

    def test_keyboard_interrupt(self):
        with patch("builtins.input", side_effect=KeyboardInterrupt), redirect_stdout(self.output):
            run_interactive_menu(self.project_root)

        self.assertIn("Exiting NGSIM Driving Behavior Predictor", self.output.getvalue())

    def test_end_of_input(self):
        with patch("builtins.input", side_effect=EOFError), redirect_stdout(self.output):
            run_interactive_menu(self.project_root)

        self.assertIn("Exiting NGSIM Driving Behavior Predictor", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()