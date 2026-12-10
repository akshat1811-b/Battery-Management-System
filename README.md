# Battery Management System (BMS) — Degradation & RUL Prediction

A machine learning pipeline for analyzing lithium-ion battery cycling data, tracking State of Health (SoH) degradation, and predicting Remaining Useful Life (RUL) using regression modeling.

## Overview
Accurate estimation of battery health and remaining lifespan is critical for electric vehicles and energy storage systems. This project processes experimental battery cycling telemetry (`Battery_dataset.csv`) to model capacity fade over charge/discharge cycles and forecast end-of-life thresholds.

## Project Structure
```text
Battery-Management-System/
├── Battery_dataset.csv   # Cycling telemetry dataset (voltage, current, temperature, capacity, cycles)
├── main.py               # Data preprocessing, regression training, evaluation, and visualization
├── minputs.py            # Input feature configuration and parameter definitions
└── README.md             # Project documentation
```

## Tech Stack
* **Language:** Python 3.11
* **Data Processing:** NumPy, Pandas
* **Modeling & Evaluation:** Scikit-learn (Linear Regression)
* **Visualization:** Matplotlib
