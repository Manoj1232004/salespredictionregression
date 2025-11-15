# PBL-7: Sales Prediction (Regression)

## Project Overview
Predict future sales for retail stores using machine learning regression techniques.

## Dataset
**Source**: Rossmann Store Sales Dataset (Kaggle)
For demo purposes, synthetic data is generated in the code.

## Features
- Store, DayOfWeek, Customers, Open, Promo, SchoolHoliday, StoreType

## Models Implemented
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## How to Run

### Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Execute
```bash
python sales_prediction_simple.py
```

## Output Files
- `eda_plots.png` - Exploratory Data Analysis visualizations
- `model_results.png` - Model predictions and feature importance
- `model_results.csv` - Performance metrics comparison

## Evaluation Metrics
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score (Coefficient of Determination)

## Project Structure
```
PBL-7_Sales_Prediction_Regression/
├── sales_prediction_simple.py   # Main implementation
├── synopsis.md                  # Project synopsis
├── README.md                    # This file
└── report.md                    # Final project report
```

## Key Insights
- Promotions significantly impact sales
- Number of customers strongly correlates with sales
- Random Forest typically provides best performance
