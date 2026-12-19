# Intrusion Detection in Industrial IoT Networks with Machine Learning
**Lab environment built in VirtualBox for a course at ISIMa; the VMs were deleted afterwards, so this repository keeps the documentation.**

A machine-learning detector that classifies industrial IoT network traffic as **normal** or **attack**, with a small web app to try the trained models on your own CSV files.

> Academic project, Master Professionnel Expert Réseaux, ISIMa (Institut Supérieur d'Informatique de Mahdia). Supervisor: Mme Marrakshi Sirine.

## Context

Industry 4.0 connects sensors, PLCs and supervision systems to the network. This improves monitoring but exposes industrial communications to cyberattacks that can disrupt operations. The goal of this project is to identify suspicious traffic automatically.

## Pipeline

```
Labelled traffic  ->  Preprocessing  ->  Model (Decision Tree / Random Forest)  ->  Normal or Attack
```

## Dataset

- **WUSTL-IIoT-2021**, network traffic captured in an industrial IoT environment (dataset not included in this repository because of its size).
- 1,194,464 records and 49 columns at the start; binary label: Normal (0) / Attack (1).

## Preprocessing

- Explored columns and values, identified the target variable.
- Removed columns that could leak information about the attack type or are specific to individual attacks (`StartTime`, `LastTime`, `SrcAddr`, `DstAddr`, `sIpId`, `dIpId`), as recommended by the dataset authors.
- Removed redundant features.
- Final dataset: 1,194,464 records, 38 features and 1 target column.

## Training

- Stratified split: 80 % training (955,571 records) and 20 % testing (238,893 records), so both sets keep the same class proportions.
- Two models trained with scikit-learn: **Decision Tree** and **Random Forest**.
- Trained models saved with `joblib` for use in the app.

## Results

Evaluated on the same 238,893 test records:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Decision Tree | 99.9950 % | 99.9540 % | 99.9770 % | 99.9655 % |
| Random Forest | 99.9967 % | 99.9943 % | 99.9598 % | 99.9770 % |

- **Decision Tree:** slightly higher recall (detects a few more attacks) and a shorter training time.
- **Random Forest:** slightly higher accuracy, precision and F1-score, with fewer false alarms, but a longer training time.

## Web application

A Streamlit interface lets you:

- choose the model (Decision Tree or Random Forest),
- upload a CSV file of network traffic,
- check that the required features are present,
- classify each record and view predictions and statistics,
- compare model performance.

Run it locally:

```bash
pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn
streamlit run app.py
```

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit, Google Colab, Visual Studio Code.

## Limitations and next steps

- Scores this close to 100 % mostly reflect how separable this dataset is, so the models should be validated on other datasets before any real deployment.
- Planned improvements: test on other datasets and industrial environments, study generalization, explore real-time traffic analysis, and improve detection and visualization.

## Repository contents

```
README.md
docs/        presentation (PDF)
screenshots/ app interface and results
```

Add here, if you have them: the Colab notebook, `app.py` and the saved model files.

## Author

**Khaoula Lamine, Master student in Computer Engineering: Networks Expert.**
