# NGSIM Driving Behavior Predictor

A machine learning project that predicts vehicle speed three seconds into the future and whether a vehicle changes lanes within the next three seconds using historical vehicle trajectories and surrounding traffic conditions from the NGSIM US-101 dataset.

## 1. Prerequisites

- Python 3.12
- NGSIM US-101 vehicle trajectory dataset
- Internet connection for dependency installation

## 2. Obtain the Source Code

Download and extract the repository ZIP file or clone the repository:

```bash
git clone https://github.com/SebastianMunozCodes/ngsim-driving-behavior-predictor.git
cd ngsim-driving-behavior-predictor
```

If using the ZIP file, navigate to the extracted project directory before continuing.

## 3. Set Up the Python Environment

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the virtual environment on macOS or Linux:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify the installation:

```bash
python -m pip check
```

The required packages and their versions are specified in `requirements.txt`.

## 4. Dataset Setup

Place the supplied raw NGSIM US-101 dataset at the following location:

```text
data/raw/ngsim_us101.csv
```

The raw dataset is provided separately from the GitHub repository.

The project automatically performs data preprocessing, prediction target construction, feature engineering, and vehicle-based dataset splitting.

No manual preprocessing is required.

## 5. Run the Project

All commands should be executed from the project root directory.

### Interactive Menu

```bash
python3 main.py
```

The following options are available:

```text
1. Run Regression Experiments
2. Run Classification Experiments
3. Run Clustering Experiments
4. Run Neural Network Experiments
5. Run Comparative Evaluation
6. Run All Experiments
7. View Saved Experimental Results
0. Exit
```

Select option 6 to execute the complete experimental pipeline.

The dataset is prepared once and reused throughout the interactive session. Results become available in the results viewer after the corresponding experiments have successfully completed during the current session.

### Command-Line Execution

The complete experimental pipeline can also be executed directly:

```bash
python3 main.py --all
```

Individual experiment categories can be executed using the following commands:

| Command | Description |
|---|---|
| `python3 main.py --regression` | Run regression experiments |
| `python3 main.py --classification` | Run classification experiments |
| `python3 main.py --clustering` | Run clustering experiments |
| `python3 main.py --neural-networks` | Run neural network experiments |
| `python3 main.py --compare` | Perform comparative evaluation using existing experimental results |
| `python3 main.py --all` | Run all experiments and comparative evaluation |
| `python3 main.py --help` | Display available command-line arguments |

The comparative evaluation requires results from all four experiment categories.

For a complete reproduction of the experimental results, use `--all`.

## 6. Generated Outputs

The project automatically creates the required output directories and exports processed datasets, experimental results, predictions, and visualizations.

| Directory | Contents |
|---|---|
| `data/processed/` | Cleaned and labeled datasets |
| `results/regression/` | Regression results |
| `results/classification/` | Classification results |
| `results/clustering/` | Clustering and cluster-enhanced classification results |
| `results/neural_networks/` | Neural network results |
| `results/comparative/` | Comparative evaluation and feature ablation results |
| `visualizations/` | Generated experimental figures |

Existing experimental outputs may be overwritten when experiments are executed again.

The exploratory data analysis and prediction target visualizations were generated separately through the Jupyter notebooks and are included in the repository.

## 7. Jupyter Notebooks

The exploratory notebooks are located in `notebooks/`:

- `01_exploratory_data_analysis.ipynb`
- `02_prediction_target_construction.ipynb`

To launch Jupyter Notebook:

```bash
jupyter notebook
```

The notebooks are supplementary and are not required to execute the main experimental pipeline.

## 8. Automated Tests

Run the complete experimental pipeline before executing the automated test suite, as the comparative evaluation tests require previously generated experimental results.

Run the complete automated test suite:

```bash
python3 -m unittest discover -s tests -v
```

The project contains 116 automated tests covering data loading, preprocessing, prediction target construction, feature engineering, dataset preparation, machine learning models, comparative evaluation, and interactive menu functionality.

## 9. CodeBench Execution

### Extract the Source Code

If using the submitted ZIP file, extract it using Python's built-in ZIP utility:

```bash
python3 -m zipfile -e ngsim-driving-behavior-predictor.zip .
```

Navigate to the extracted project directory before continuing.

### Environment Setup

CodeBench uses a shared Python environment that may not contain all the required dependencies. An isolated virtual environment is recommended to avoid dependency conflicts.

Verify the Python version:

```bash
python3 --version
```

Create an isolated virtual environment:

```bash
mkdir -p ~/.venvs
python3 -m venv ~/.venvs/ngsim
```

Activate the virtual environment:

```bash
source ~/.venvs/ngsim/bin/activate
```

Verify that the isolated Python environment is active:

```bash
which python3
```

Navigate to the extracted project root directory and install the required dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python3 -m pip check
```

Verify the required library imports:

```bash
python3 -c "import numpy, pandas, sklearn, scipy, matplotlib, tensorflow, keras; print('All required libraries imported successfully.')"
```

### Dataset Setup

Ensure that the supplied raw dataset is located at:

```text
data/raw/ngsim_us101.csv
```

### Execute the Project

Run the complete experimental pipeline:

```bash
MPLBACKEND=Agg python3 main.py --all
```

Alternatively, launch the interactive menu:

```bash
MPLBACKEND=Agg python3 main.py
```

Select option 6 to run all experiments.

### Run Automated Tests

Ensure that the complete experimental pipeline has successfully finished before running the automated tests.

```bash
MPLBACKEND=Agg python3 -m unittest discover -s tests -v
```

### Subsequent Sessions

The virtual environment does not need to be recreated or the dependencies reinstalled for every session. If the environment already exists, activate it using:

```bash
source ~/.venvs/ngsim/bin/activate
```

Then navigate to the project root directory and execute the desired command.

The complete experimental pipeline may require approximately 20–30 minutes
or longer in CodeBench, depending on available computational resources and
server load. This is primarily due to five-fold cross-validation,
hyperparameter tuning, clustering, and neural network training.

Progress is displayed in the terminal throughout execution.

### Additional Notes

- The complete experimental pipeline has been successfully executed and
  verified in CodeBench using Python 3.12.3.
- All 116 automated tests passed on both macOS and CodeBench.
- The complete pipeline generates 34 experimental CSV files, 34 experimental
  visualizations, and two processed datasets.
- Seven additional exploratory and target construction visualizations are
  included in the repository.
- GPU hardware is not required.
- TensorFlow and its dependencies may require a substantial initial download.
- Execution time and numerical results may vary depending on the hardware
  and operating environment.
- The virtual environment is stored outside the project directory and
  should not be included in the submission.