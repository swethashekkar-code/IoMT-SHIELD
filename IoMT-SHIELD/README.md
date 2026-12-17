# IoMT-SHIELD

**Adaptive Optimization and Hierarchical Ensemble Learning Framework for Binary and Multi-Class Intrusion Detection in IoMT Networks**

## About the Project

IoMT-SHIELD is a machine learning and deep learning-based framework for detecting malicious activities in Internet of Medical Things (IoMT) networks. It combines data preprocessing, feature selection, optimization, Transformer-based learning, hierarchical classification, and ensemble learning to identify network intrusions.

## Dataset

**CIC-IoMT2024 WiFi-MQTT Dataset**

Kaggle Link: https://www.kaggle.com/datasets/limamateus/cic-iomt-2024-wifi-mqtt

## Technologies Used

- Python 3.12.4
- PyCharm 2024.1 Community Edition
- NumPy and Pandas
- Scikit-learn
- PyTorch
- XGBoost
- CatBoost
- LightGBM

## Project Modules

1. Deep Data-Folder Exploration
2. Traffic Quality Refinement
3. Adaptive Class-Boundary SMOTE (ACBS-SMOTE)
4. Mutual-Information Adaptive Redundancy Screening (MIRAS)
5. Adaptive Red Panda Optimization (ARPO)
6. Spatial-Temporal Tabular Transformer (ST-TabTransformer)
7. Hierarchical Binary and Multi-Class Detection
8. Adaptive XGBoost, CatBoost, and LightGBM Ensemble
9. Evaluation and Reporting

## Project Structure

```text
IoMT-SHIELD/
│
├── data/
├── modules/
│   ├── 01_explore_data.py
│   ├── 02_traffic_quality_refinement.py
│   ├── 03_acbs_smote.py
│   ├── 04_miras.py
│   ├── 05_arpo.py
│   ├── 06_st_tabtransformer.py
│   ├── 07_hierarchical_detection.py
│   ├── 08_adaptive_ensemble.py
│   └── 09_evaluate.py
│
├── results/
├── main.py
├── requirements.txt
└── README.md
```

## Execution

Run the complete project pipeline using:

```bash
python main.py
```

## Evaluation Metrics

Accuracy, Precision, Recall, F1-score, Macro-F1, MCC, False Positive Rate, ROC analysis, and feature reduction.
