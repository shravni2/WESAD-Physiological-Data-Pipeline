# WESAD Wearable Sensor Data Pipeline & Stress Detection

A Python-based batch data processing and machine learning project that transforms raw wearable physiological sensor recordings into a structured feature dataset for binary stress classification. The project focuses on data ingestion, signal preprocessing, time-series segmentation, feature engineering, class balancing, and downstream model evaluation.

## Project at a glance

| Metric | Recorded value |
| --- | ---: |
| Subject files processed | 15 |
| Physiological signal channels | 3 |
| Labeled feature windows | 150,813 |
| Features per window | 10 |
| Window length | 256 samples |
| Window stride | 128 samples |
| Tuned Gradient Boosting test accuracy | 98.06% |

## Data engineering architecture

```mermaid
flowchart TD
    A["WESAD dataset / Kaggle"] --> B["Recursive discovery of subject pickle files"]
    B --> C["Subject-by-subject ingestion"]
    C --> D["Extract ECG, EDA, temperature and labels"]
    D --> E["Flatten arrays and truncate to common length"]
    E --> F["ECG band-pass filtering"]
    F --> G["Sliding windows: 256 samples, stride 128"]
    G --> H["Majority label filtering and remapping"]
    H --> I["Statistical feature extraction"]
    I --> J["NumPy feature matrix: 150,813 x 10"]
    J --> K["Stratified train/test split"]
    K --> L["SMOTE and scaling experiment"]
    K --> M["Standardization without SMOTE"]
    L --> N["Baseline classification experiments"]
    M --> O["Model comparison and hyperparameter tuning"]
    O --> P["Serialize Gradient Boosting model and scaler"]
    P --> Q["Streamlit feature-based inference prototype"]
```

## Dataset and ingestion

The project uses the [WESAD (Wearable Stress and Affect Detection) dataset](https://www.kaggle.com/datasets/orvile/wesad-wearable-stress-affect-detection-dataset), downloaded through `opendatasets`.

The notebook recursively discovers the 15 subject-level `.pkl` files and deserializes them using Python's `pickle` module with Latin-1 decoding. Each recording is processed individually to avoid keeping all raw subject DataFrames in memory simultaneously.

The ingestion stage extracts three chest-worn sensor signals and their associated labels:

| Field | Description |
| --- | --- |
| ECG | Electrocardiogram |
| EDA | Electrodermal activity |
| Temp | Skin temperature |
| label | Original WESAD annotation |

The arrays are flattened, truncated to the shortest common length and assembled into a Pandas DataFrame per subject. This enforces equal column lengths; it does not independently verify timestamp alignment or missing-value integrity.

## Data transformation and feature engineering

- **Signal preprocessing:** Fourth-order Butterworth band-pass filter (0.5–45 Hz) applied to ECG, with a sampling rate of 700 Hz and forward-backward filtering using SciPy.
- **Sliding-window segmentation:** 256-sample windows with a 128-sample stride (50% overlap), corresponding to approximately 0.366 seconds per window.
- **Label normalization:** Each window receives its majority label. Baseline (`1`) is mapped to `0`, stress (`2`) remains `2`, and windows dominated by other labels are excluded.
- **Feature extraction:** Ten statistical features are calculated per retained window, with guards against undefined skewness and kurtosis for constant ECG segments.
- **Memory management:** Subject DataFrames are deleted after processing and garbage collection is explicitly invoked. Extracted feature rows and labels are accumulated in memory.
- **Data preparation:** A stratified 80:20 train/test split is used, followed by standardization. An additional experimental branch applies SMOTE to the training partition before scaling.

### Feature schema

| Signal | Engineered features | Count |
| --- | --- | ---: |
| ECG | Mean, standard deviation, skewness, kurtosis, maximum, minimum | 6 |
| EDA | Mean, standard deviation | 2 |
| Temperature | Mean, standard deviation | 2 |
| **Total** | | **10** |

The feature order is `ECG_mean`, `ECG_std`, `ECG_skew`, `ECG_kurtosis`, `ECG_max`, `ECG_min`, `EDA_mean`, `EDA_std`, `Temp_mean`, `Temp_std`.

### Class distribution

| Class | Original windows | Training before SMOTE | Training after SMOTE |
| --- | ---: | ---: | ---: |
| Baseline (0) | 96,311 | 77,049 | 77,049 |
| Stress (2) | 54,502 | 43,601 | 77,049 |
| Total | 150,813 | 120,650 | 154,098 |

The held-out partition contains 30,163 windows and is not oversampled. The SMOTE branch is separate from the later standardized, non-SMOTE model comparison and tuning branch.

## Exploratory data analysis

The notebook includes raw sensor plots, raw-versus-filtered ECG comparisons, label distributions, histograms, boxplots, correlation heatmaps and PCA visualizations. These provide exploratory checks on signal characteristics and extracted features. PCA is used for visualization rather than as a required model input transformation.

## Machine learning experiments

The notebook evaluates classical classifiers and uses three-fold `GridSearchCV` and `RandomizedSearchCV` for selected hyperparameter searches.

The following accuracies are from the saved outputs of the later model comparison and tuning cells (the branch without SMOTE).

| Model | Baseline accuracy | Tuned accuracy |
| --- | ---: | ---: |
| Logistic Regression | 84.73% | 84.73% |
| K-Nearest Neighbors | 92.19% | Not recorded |
| SVM (Linear) | 83.24% | — |
| SVM (RBF) | 91.10% | 95.33% |
| Decision Tree | 97.46% | — |
| Random Forest | 97.81% | 97.71% |
| Gradient Boosting | 97.71% | **98.06%** |
| Gaussian Naive Bayes | 83.39% | — |

AdaBoost and Extra Trees are also defined in the earlier experimental branch, but that recorded run was interrupted before its full comparison completed.

Gradient Boosting has the highest verified tuned accuracy among the available saved results. Its recorded best parameters are `n_estimators=300`, `learning_rate=0.05`, and `max_depth=7`. The notebook also includes confusion matrices, ROC curves and feature importance visualizations.

## Model serving prototype

The notebook contains a Streamlit interface for entering the ten engineered features, applying the saved `StandardScaler` and predicting baseline or stress with a serialized Gradient Boosting model. It generates `app.py`, `best_model_gb.pkl` and `scaler.pkl` through notebook cells. The prototype accepts precomputed features, not raw signals or a live wearable feed.

## Tech stack

- **Data ingestion:** opendatasets, pickle, glob, os
- **Data processing:** NumPy, Pandas
- **Signal processing and statistics:** SciPy
- **Machine learning:** scikit-learn, imbalanced-learn
- **Visualization:** Matplotlib, Seaborn
- **Progress monitoring:** tqdm
- **Inference prototype:** Streamlit
- **Development:** Jupyter Notebook / Google Colab

## Getting started

Python 3.10–3.12 is a suggested environment; the saved Colab outputs show Python 3.12. Install the dependencies from the repository root:

```bash
python -m venv .venv
```

Activate the environment (`.venv\\Scripts\\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then run:

```bash
python -m pip install -r requirements.txt
jupyter notebook aiml_miniproject.ipynb
```

The dataset download cell may request Kaggle authentication. Do not commit API credentials.

For a local run, change the Colab-specific dataset path to the actual location, for example:

```python
DATA_DIR = "./wesad-wearable-stress-affect-detection-dataset/WESAD"
```

### Notebook reproducibility notes

This is an experimental notebook, not a fully packaged production pipeline. Before a clean run:

1. Initialize the example `data` DataFrame before the raw-signal visualization cells (for example, `data = process_subject(pkl_files[0])`, followed by `data["ECG_filt"] = bandpass_filter(data["ECG"].values)`).
2. Choose one preprocessing branch and retain its matching scaler. The later Gradient Boosting model uses the non-SMOTE standardized features.
3. Skip optional interrupted or incomplete experiments if only the Gradient Boosting model is needed. The early SMOTE experiment and the later KNN tuning are not fully recorded.
4. Run the model/scaler saving cell before any cells that load those files. Execute the `%%writefile app.py` cell before launching Streamlit.
5. Skip Colab-only `files.download()` cells when running locally. Install packages once in the environment rather than reinstalling scikit-learn mid-session.

After generating the app and matching model artifacts, run:

```bash
streamlit run app.py
```

Only load pickle files from trusted sources. Keep the same scikit-learn version used to serialize the model; regenerate the model and scaler if the original version is unknown.

## Repository structure

```text
.
├── aiml_miniproject.ipynb    # Data pipeline, experiments and app generation
├── README.md
└── requirements.txt
```

Optional generated artifacts: `app.py`, `best_model_gb.pkl`, `scaler.pkl`. The raw dataset is downloaded separately and should not be committed.

## Evaluation limitations and next steps

- The random split is performed at the window level, so overlapping windows and recordings from the same subject can appear in both training and test partitions. The recorded 98.06% accuracy is an internal window-level result, not evidence of generalization to unseen subjects.
- A stronger evaluation should preserve subject IDs, split by subject before segmentation and use grouped cross-validation or leave-one-subject-out testing.
- Add explicit schema, missing-value, finite-value and timestamp validation, and retain subject/window provenance in the processed dataset.
- For a reusable ETL workflow, separate ingestion, preprocessing, feature extraction and training into modules; persist a versioned feature dataset (e.g., Parquet) and add automated data quality tests.
- Fit preprocessing and any resampling within each training fold for cross-validation. Serialize a single consistent preprocessing/model pipeline.
- Add a raw-signal inference path with identical filtering and windowing. The current Streamlit interface is a demonstration, not a clinical diagnostic tool.

These are proposed improvements, not components already implemented.

## Dataset attribution

WESAD: Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., and Van Laerhoven, K. (2018). *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* Proceedings of ICMI 2018. Dataset used for an academic machine learning and data engineering project.

- Dataset mirror: https://www.kaggle.com/datasets/orvile/wesad-wearable-stress-affect-detection-dataset
