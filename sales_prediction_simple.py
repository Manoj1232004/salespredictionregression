"""
Sales Prediction using Machine Learning
Simple Academic Project Implementation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("Sales Prediction Project")
print("=" * 50)

# Load sample data (replace with actual Rossmann dataset)
np.random.seed(42)
n = 5000

data = pd.DataFrame({
    'Store': np.random.randint(1, 50, n),
    'DayOfWeek': np.random.randint(1, 8, n),
    'Customers': np.random.randint(200, 1500, n),
    'Open': np.random.choice([0, 1], n, p=[0.1, 0.9]),
    'Promo': np.random.choice([0, 1], n, p=[0.6, 0.4]),
    'SchoolHoliday': np.random.choice([0, 1], n, p=[0.8, 0.2]),
    'StoreType': np.random.choice(['a', 'b', 'c', 'd'], n),
})

# Create target variable with realistic pattern
data['Sales'] = (
    5000 +
    data['Customers'] * 3 +
    data['Promo'] * 1500 +
    data['Open'] * 4000 +
    np.random.normal(0, 500, n)
).astype(int)

print(f"\nDataset: {data.shape[0]} rows, {data.shape[1]} columns")
print(data.head())

# EDA
print("\n1. Exploratory Data Analysis")
print(data.describe())

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(data['Sales'], bins=30, edgecolor='black')
plt.title('Sales Distribution')
plt.xlabel('Sales')

plt.subplot(1, 2, 2)
data.groupby('Promo')['Sales'].mean().plot(kind='bar')
plt.title('Sales by Promotion')
plt.xlabel('Promo')
plt.ylabel('Avg Sales')
plt.tight_layout()
plt.savefig('eda_plots.png')
print("✓ Saved EDA plots")

# Preprocessing
print("\n2. Data Preprocessing")
df = data.copy()
df['StoreType'] = LabelEncoder().fit_transform(df['StoreType'])

X = df.drop('Sales', axis=1)
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training: {len(X_train)}, Testing: {len(X_test)}")

# Model Training
print("\n3. Model Training")
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {'RMSE': rmse, 'MAE': mae, 'R²': r2}
    print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}, R²={r2:.3f}")

# Model Comparison
print("\n4. Model Comparison")
comparison = pd.DataFrame(results).T
print(comparison)
comparison.to_csv('model_results.csv')

# Best model visualization
best_model = max(results, key=lambda x: results[x]['R²'])
print(f"\nBest Model: {best_model}")

model = models[best_model]
y_pred = model.predict(X_test)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title(f'{best_model} - Predictions')

plt.subplot(1, 2, 2)
if hasattr(model, 'feature_importances_'):
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(7)
    plt.barh(importance['Feature'], importance['Importance'])
    plt.xlabel('Importance')
    plt.title('Feature Importance')
    plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig('model_results.png')
print("✓ Saved results")

print("\n" + "=" * 50)
print("Project Complete!")
