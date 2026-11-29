
# NGSIM Driving Behavior Predictor

A machine learning project designed to predict vehicle speed and lane-changing behavior three seconds into the future using historical vehicle trajectories and surrounding traffic conditions from the NGSIM US-101 dataset.

## Features

- **Speed Prediction:** Predict future vehicle speed using Linear Regression, Ridge, and Lasso models.
- **Lane-Change Prediction:** Predict upcoming lane changes using Logistic Regression and Decision Trees.
- **Driving Behavior Clustering:** Identify patterns in driving behavior using K-Means clustering.
- **Deep Learning:** Compare neural network performance against traditional machine learning models.
- **Data Analysis and Visualization:** Explore vehicle trajectories, traffic conditions, driving patterns, and model performance.

## Tech Stack

- **Language:** Python 3.12
- **Libraries:** Pandas, NumPy, Matplotlib, Scikit-learn
- **Development Tools:** VS Code, Jupyter Notebook, Git, GitHub

## Getting Started

### Prerequisites

- Python 3.12
- Git
- NGSIM US-101 Vehicle Trajectory Dataset

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/SebastianMunozCodes/ngsim-driving-behavior-predictor.git
   cd ngsim-driving-behavior-predictor
   ```

2. Create a virtual environment:

   ```bash
   python3.12 -m venv .venv
   ```

3. Activate the virtual environment:

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

   Windows:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Place the NGSIM US-101 dataset in:

   ```
   data/raw/ngsim_us101.csv
   ```

## Dataset

The project uses the Next Generation Simulation (NGSIM) US-101 Vehicle Trajectory Dataset provided by the U.S. Department of Transportation Federal Highway Administration.

The selected dataset contains approximately 332,936 observations across 785 vehicles, recorded at 0.1-second intervals over a five-minute period.

## Project Status

Currently under development.
