# Air Quality Prediction (KDD Cup 2018)

This repository contains a machine learning solution for the [KDD Cup 2018](https://biendata.com/competition/kdd_2018/) data mining competition. The main objective is to predict air quality (AQ) indices—specifically PM2.5, PM10, and O3—for the next 48 hours in Beijing and London.

Our ensemble pipeline leverages **Sequence-to-Sequence (Seq2Seq)** neural networks and **XGBoost**, combined via **ZOOpt-based model aggregation**, achieving **31st place** on the final competition [leaderboard](https://biendata.com/competition/kdd_2018/ranking_list/).

---

## Table of Contents
1. [Project Structure](#project-structure)
2. [Data Exploration & Preprocessing](#data-exploration--preprocessing)
3. [Models Architecture](#models-architecture)
   - [Seq2Seq Models](#seq2seq-models)
   - [XGBoost Models](#xgboost-models)
4. [Model Aggregation & Ensembling](#model-aggregation--ensembling)
5. [Getting Started & Installation](#getting-started--installation)
6. [How to Run](#how-to-run)
7. [Results](#results)

---

## Project Structure

```text
air-quality-prediction/
├── data_preprocess.py        # Top-level script to preprocess data
├── train.py                  # Top-level script to train the Seq2Seq models
├── exploration/              # Jupyter Notebooks for data analysis and visualization
│   ├── bj_aq_data_exploration.ipynb
│   ├── bj_weather_data_exploration.ipynb
│   ├── clusting.ipynb
│   └── ...
├── preprocess/               # Helper scripts for cleaning and splitting data
│   ├── aq_data_preprocess.py
│   ├── meo_data_preprocess.py
│   └── train_dev_set_split.py
├── model/                    # Model definition and training logic
│   ├── seq2seq/              # Encoder-Decoder models and utilities
│   │   ├── seq2seq_model.py
│   │   ├── seq2seq_data_util.py
│   │   └── train_seq2seq.py
│   ├── xgboost/              # XGBoost training and data preparation
│   │   ├── train_xgboost.py
│   │   └── xgboost_data_util.py
│   └── model_data_util.py
├── utils/                    # Common helper modules
│   ├── aggregation.py        # Optimization script using ZOOpt
│   ├── metrics.py            # Evaluation metrics (SMAPE)
│   ├── aq_data_util.py
│   └── ...
├── results/                  # Training logs and model evaluation outputs
│   └── ...
└── .gitignore
```

---

## Data Exploration & Preprocessing

### 1. Exploratory Data Analysis (EDA)
Several notebooks in the [exploration/](exploration/) folder analyze spatial features, station correlations, and temporal patterns:
- **Spatial Distribution**: [bj_weather_data_exploration.ipynb](exploration/bj_weather_data_exploration.ipynb) visualizes the spatial coordinates of weather and air quality monitoring sites.
- **Correlation Analysis**: [bj_aq_data_exploration.ipynb](exploration/bj_aq_data_exploration.ipynb) analyzes correlations between different locations to exploit regional wind and weather dependencies.
- **Clustering**: [clusting.ipynb](exploration/clusting.ipynb) clusters stations in Beijing based on their historical air quality profiles to group stations with similar patterns.

### 2. Missing Value Imputation
We clean the raw station data and handle missing entries in two main steps:
1. **Removing Duplicates**: Hour-level records are checked, and duplicated entries are removed.
2. **Imputation Strategy**:
   - **Continuous Gaps (≥ 5 hours)**: If the station misses data for a long block, we drop the corresponding (X, y) training pairs to avoid introducing massive interpolation errors.
   - **Short Gaps (< 5 hours)**: Values are linearly interpolated using the hour records immediately before and after the gap.
   - **Station-wide NaNs**: If data for a specific station is completely missing but others are online, we find the geographically nearest station and copy its normalized values.

### 3. Dataset Splitting
Data is split chronologically into:
- **Training Set (2017-01-01 to 2018-03-28)**: Used to fit single models (Seq2Seq, XGBoost).
- **Validation Set**: Used for hyperparameter tuning and model checkpoint selection.
- **Aggregation Set**: Used to optimize ensemble blending weights.
- **Test Set**: Final prediction targets for KDD submission.

### 4. Oversampling for SMAPE Optimization
The competition evaluates submissions using **Symmetric Mean Absolute Percentage Error (SMAPE)**:

$$\text{SMAPE} = \frac{2}{n} \sum_{i=1}^n \frac{|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$$

Standard loss functions like $L_1$, $L_2$, or Huber loss focus on absolute differences, making models prioritize fitting high air-pollution spikes over cleaner low-value periods. Because SMAPE measures relative error, a small absolute error on a small actual value heavily penalizes the score.

To align model optimization with the SMAPE metric:
- We compute the mean PM2.5/PM10 value of each target window.
- The samples with the lowest targets (the smallest **oversample_part**, e.g., bottom 40%) are repeated multiple times (e.g., 10 times) in the training batch.
- This oversampling strategy shifts the gradient optimization target towards low-concentration regions, yielding a **0.02 to 0.04 reduction in SMAPE** on the validation set.

---

## Models Architecture

We implement two main model families to capture different aspects of time-series air quality patterns.

### 3.1 Seq2Seq Models
The sequence-to-sequence model uses an LSTM Encoder-Decoder architecture to map historical time series (past weather & AQ) to future forecasts (next 48 hours).

#### A. Day Model
Air quality features show strong cyclical daily trends. The **Day Model** first predicts the daily mean values of the air quality parameters for the next 2 days. It then scales and overlays a pre-calculated daily hour-by-hour trend profile to recover the 48-hour output. This simplifies the decoder task, making the model highly robust against noise.

#### B. Hour Model (Predicting 2 Days Together)
Directly outputs all 48 hours of predictions in a single sequence prediction step. The encoder processes the historical hourly sequence, and the decoder generates all 48 steps sequentially, utilizing historical patterns and predicted meteorological features.

#### C. Hour Model (Predicting 1 Day at a Time)
Instead of predicting 48 hours in one step, this model predicts 24 hours (Day 1) first. The predictions of Day 1 are then recursively fed back into the encoder input state to autoregressively forecast the next 24 hours (Day 2). This reduces the prediction horizon per decoder pass, alleviating standard sequence-to-sequence error accumulation.

### 3.2 XGBoost Models
A gradient boosting regressor ([train_xgboost.py](model/xgboost/train_xgboost.py)) is used to complement the deep learning models:
- Features are extracted from historical windows (means, standard deviations, and ranges of air quality and weather).
- Individual XGBoost regressors are trained to predict the future mean and range characteristics of each station.
- These forecasted statistics are then mapped back to a full 48-hour temporal pattern using historical daily statistics.

---

## Model Aggregation & Ensembling

Ensembling is key to stabilizing time-series predictions. In [utils/aggregation.py](utils/aggregation.py), we combine predictions from different model checkpoints:
- **Optimization Objective**: Direct minimization of SMAPE on the validation/aggregation dataset.
- **Methodology**: We utilize the **ZOOpt** library (Zeroth-Order Optimization) to search for optimal weights $x_0, x_1, x_2$ for different model predictions:
  $$\hat{y}_{\text{final}} = x_0 y_{\text{pred\_L1\_1}} + x_1 y_{\text{pred\_L1\_2}} + x_2 y_{\text{pred\_L1\_3}}$$
- The resulting optimized combination is evaluated on the aggregation set and then used to generate final predictions on the test set.

---

## Getting Started & Installation

### Dependencies
Ensure you have Python 3.6+ installed. The following libraries are required:
- TensorFlow (1.x, e.g., `tensorflow-gpu==1.15.0`)
- Keras (compatible with TensorFlow 1.x backend)
- XGBoost
- ZOOpt (for black-box model optimization)
- pandas, numpy, scikit-learn
- openpyxl, xlrd (for reading Excel location sheets)
- matplotlib, seaborn (for notebooks)

You can install the core dependencies via pip:
```bash
pip install tensorflow-gpu==1.15.0 keras xgboost zoopt pandas numpy scikit-learn openpyxl xlrd matplotlib seaborn
```

---

## How to Run

### Step 1: Preprocess Data
Run the preprocessing script to clean, impute, and generate train-dev splits for both Beijing and London:
```bash
python data_preprocess.py
```

### Step 2: Train Seq2Seq Models
Train the Seq2Seq networks using `train.py`. The script accepts command line arguments to configure the model type:
```bash
python train.py [model_type] [data_type] [gap_mode] [horizon_mode]
```
- **`model_type`**: `day_model` or `hour_model`
- **`data_type`**: `norm_data` or `original_data`
- **`gap_mode`**: `1` (predicting from noon/gap) or `0` (predicting from night/no gap)
- **`horizon_mode`**: `one` (predicts 1 day at a time recursively) or `two` (predicts 2 days together)

*Example (Train Hour Model predicting 1 day at a time, using normalized data):*
```bash
python train.py hour_model norm_data 1 one
```

### Step 3: Train XGBoost Models
Run the XGBoost baseline regressors:
```bash
python -m model.xgboost.train_xgboost
```

### Step 4: Model Aggregation
After training models and saving prediction files into the `model_preds/` directory, perform ZOOpt-based weight optimization to generate the final aggregated submissions:
```bash
python -m utils.aggregation
```

---

## Results
The training logs are saved automatically in the [results/](results/) directory:
- [single_model_bj.txt](results/single_model_bj.txt): Dev set evaluation results for Beijing single models.
- [single_model_ld.txt](results/single_model_ld.txt): Dev set evaluation results for London single models.
- [aggr_result.txt](results/aggr_result.txt): Ensemble aggregation SMAPE scores showing the improvement after ensembling.
