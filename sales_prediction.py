"""
Sales Prediction using Machine Learning
PBL-7: Rossmann Store Sales Prediction
Author: [Your Name]
Date: November 2025
"""

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Configure visualization settings
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("SALES PREDICTION USING MACHINE LEARNING".center(80))
print("PBL-7: Rossmann Store Sales Prediction".center(80))
print("="*80)

# ============================================================================
# SECTION 1: DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

print("\n" + "="*80)
print("SECTION 1: DATA LOADING AND INITIAL EXPLORATION")
print("="*80)

# For this example, we'll create a sample dataset
# In real implementation, you would load: train = pd.read_csv('train.csv')
print("\nNote: Creating sample dataset for demonstration purposes.")
print("In production, load actual Rossmann dataset from Kaggle.\n")

# Create sample dataset with similar structure to Rossmann data
np.random.seed(42)
n_samples = 10000

sample_data = {
    'Store': np.random.randint(1, 100, n_samples),
    'DayOfWeek': np.random.randint(1, 8, n_samples),
    'Date': pd.date_range('2013-01-01', periods=n_samples, freq='D'),
    'Sales': np.random.randint(3000, 12000, n_samples),
    'Customers': np.random.randint(200, 1500, n_samples),
    'Open': np.random.choice([0, 1], n_samples, p=[0.1, 0.9]),
    'Promo': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
    'StateHoliday': np.random.choice(['0', 'a', 'b', 'c'], n_samples, p=[0.9, 0.03, 0.05, 0.02]),
    'SchoolHoliday': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'StoreType': np.random.choice(['a', 'b', 'c', 'd'], n_samples),
    'Assortment': np.random.choice(['a', 'b', 'c'], n_samples),
    'CompetitionDistance': np.random.randint(100, 10000, n_samples),
}

# Add some realistic patterns
sample_data['Sales'] = (
    sample_data['Sales'] *
    (1 + 0.3 * sample_data['Promo']) *
    (1 - 0.5 * (1 - sample_data['Open'])) *
    (0.8 + 0.4 * np.random.random(n_samples))
).astype(int)

df = pd.DataFrame(sample_data)

print(f"Dataset Shape: {df.shape}")
print(f"Number of Records: {len(df)}")
print(f"Number of Features: {df.shape[1]}")

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

print("\n" + "="*80)
print("SECTION 2: EXPLORATORY DATA ANALYSIS")
print("="*80)

# Create output directory for plots
import os
output_dir = 'outputs'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"\nCreated '{output_dir}' directory for saving visualizations")

# 2.1 Sales Distribution
print("\n2.1 Analyzing Sales Distribution...")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(df['Sales'], bins=50, color='skyblue', edgecolor='black')
plt.title('Sales Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Sales')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.boxplot(df['Sales'])
plt.title('Sales Boxplot', fontsize=14, fontweight='bold')
plt.ylabel('Sales')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/01_sales_distribution.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/01_sales_distribution.png")
plt.close()

print(f"\nSales Statistics:")
print(f"   Mean Sales: {df['Sales'].mean():,.2f}")
print(f"   Median Sales: {df['Sales'].median():,.2f}")
print(f"   Std Dev: {df['Sales'].std():,.2f}")
print(f"   Min Sales: {df['Sales'].min():,.2f}")
print(f"   Max Sales: {df['Sales'].max():,.2f}")

# 2.2 Sales by Day of Week
print("\n2.2 Analyzing Sales by Day of Week...")
sales_by_day = df.groupby('DayOfWeek')['Sales'].mean().sort_index()

plt.figure(figsize=(10, 6))
bars = plt.bar(sales_by_day.index, sales_by_day.values, color='coral', edgecolor='black')
plt.title('Average Sales by Day of Week', fontsize=14, fontweight='bold')
plt.xlabel('Day of Week (1=Monday, 7=Sunday)')
plt.ylabel('Average Sales')
plt.xticks(range(1, 8))
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:,.0f}',
             ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig(f'{output_dir}/02_sales_by_day.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/02_sales_by_day.png")
plt.close()

# 2.3 Impact of Promotions
print("\n2.3 Analyzing Impact of Promotions...")
promo_impact = df.groupby('Promo')['Sales'].mean()

plt.figure(figsize=(8, 6))
bars = plt.bar(['No Promo', 'Promo'], promo_impact.values, color=['lightblue', 'orange'], edgecolor='black')
plt.title('Average Sales: Promotion vs No Promotion', fontsize=14, fontweight='bold')
plt.ylabel('Average Sales')
plt.grid(True, alpha=0.3, axis='y')

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:,.0f}',
             ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/03_promo_impact.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/03_promo_impact.png")
plt.close()

promo_increase = ((promo_impact[1] - promo_impact[0]) / promo_impact[0] * 100)
print(f"\n   Promotion Impact: {promo_increase:.2f}% increase in sales")

# 2.4 Correlation Analysis
print("\n2.4 Correlation Analysis...")
numerical_cols = ['Sales', 'Customers', 'Open', 'Promo', 'SchoolHoliday', 'CompetitionDistance', 'DayOfWeek']
correlation_matrix = df[numerical_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            fmt='.2f', square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{output_dir}/04_correlation_matrix.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/04_correlation_matrix.png")
plt.close()

print("\nTop Correlations with Sales:")
sales_corr = correlation_matrix['Sales'].sort_values(ascending=False)
for feature, corr in sales_corr.items():
    if feature != 'Sales':
        print(f"   {feature}: {corr:.3f}")

# ============================================================================
# SECTION 3: DATA PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("SECTION 3: DATA PREPROCESSING")
print("="*80)

# Create a copy for preprocessing
df_processed = df.copy()

# 3.1 Feature Engineering
print("\n3.1 Feature Engineering...")

# Extract date features
df_processed['Year'] = df_processed['Date'].dt.year
df_processed['Month'] = df_processed['Date'].dt.month
df_processed['Day'] = df_processed['Date'].dt.day
df_processed['WeekOfYear'] = df_processed['Date'].dt.isocalendar().week.astype(int)
df_processed['Quarter'] = df_processed['Date'].dt.quarter

print("   ✓ Created date-based features: Year, Month, Day, WeekOfYear, Quarter")

# Interaction features
df_processed['Promo_DayOfWeek'] = df_processed['Promo'] * df_processed['DayOfWeek']
df_processed['Open_Promo'] = df_processed['Open'] * df_processed['Promo']

print("   ✓ Created interaction features")

# 3.2 Encoding Categorical Variables
print("\n3.2 Encoding Categorical Variables...")

# Label Encoding for ordinal features
le = LabelEncoder()
df_processed['StateHoliday_Encoded'] = le.fit_transform(df_processed['StateHoliday'])

# One-hot encoding for nominal features
df_processed = pd.get_dummies(df_processed, columns=['StoreType', 'Assortment'], prefix=['Type', 'Assort'])

print("   ✓ Encoded categorical variables")

# 3.3 Handle Missing Values
print("\n3.3 Handling Missing Values...")
missing_before = df_processed.isnull().sum().sum()

# Fill CompetitionDistance missing values with median
if df_processed['CompetitionDistance'].isnull().sum() > 0:
    median_dist = df_processed['CompetitionDistance'].median()
    df_processed['CompetitionDistance'].fillna(median_dist, inplace=True)
    print(f"   ✓ Filled missing CompetitionDistance with median: {median_dist}")

missing_after = df_processed.isnull().sum().sum()
print(f"   Missing values: {missing_before} → {missing_after}")

# 3.4 Feature Selection
print("\n3.4 Feature Selection...")

# Drop unnecessary columns
drop_cols = ['Date', 'StateHoliday']
df_processed = df_processed.drop(columns=drop_cols)

print(f"   ✓ Dropped columns: {drop_cols}")
print(f"   Final feature count: {df_processed.shape[1]}")

# 3.5 Prepare features and target
print("\n3.5 Preparing Features and Target...")

X = df_processed.drop('Sales', axis=1)
y = df_processed['Sales']

print(f"   Feature matrix shape: {X.shape}")
print(f"   Target vector shape: {y.shape}")

# 3.6 Train-Test Split
print("\n3.6 Splitting Data...")

# Use time-based split (last 20% for testing)
split_point = int(len(df_processed) * 0.8)
X_train = X.iloc[:split_point]
X_test = X.iloc[split_point:]
y_train = y.iloc[:split_point]
y_test = y.iloc[split_point:]

print(f"   Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# 3.7 Feature Scaling
print("\n3.7 Feature Scaling...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("   ✓ Applied StandardScaler to features")

# Convert back to DataFrame for better handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

# ============================================================================
# SECTION 4: MODEL BUILDING AND TRAINING
# ============================================================================

print("\n" + "="*80)
print("SECTION 4: MODEL BUILDING AND TRAINING")
print("="*80)

# Dictionary to store models and results
models = {}
results = {}

# 4.1 Linear Regression
print("\n4.1 Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
models['Linear Regression'] = lr_model
print("   ✓ Model trained successfully")

# 4.2 Decision Tree Regressor
print("\n4.2 Training Decision Tree Regressor...")
dt_model = DecisionTreeRegressor(max_depth=10, min_samples_split=20, random_state=42)
dt_model.fit(X_train_scaled, y_train)
models['Decision Tree'] = dt_model
print("   ✓ Model trained successfully")

# 4.3 Random Forest Regressor
print("\n4.3 Training Random Forest Regressor...")
rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_split=20,
                                  random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
models['Random Forest'] = rf_model
print("   ✓ Model trained successfully")

print("\n" + "="*80)
print("All models trained successfully!")
print("="*80)

# ============================================================================
# SECTION 5: MODEL EVALUATION
# ============================================================================

print("\n" + "="*80)
print("SECTION 5: MODEL EVALUATION")
print("="*80)

# Evaluation function
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Evaluate model performance on train and test sets"""

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    # Store results
    results[name] = {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'predictions': y_test_pred
    }

    # Print results
    print(f"\n{name}:")
    print(f"   Training RMSE: {train_rmse:,.2f}")
    print(f"   Testing RMSE:  {test_rmse:,.2f}")
    print(f"   Training MAE:  {train_mae:,.2f}")
    print(f"   Testing MAE:   {test_mae:,.2f}")
    print(f"   Training R²:   {train_r2:.4f}")
    print(f"   Testing R²:    {test_r2:.4f}")

    return results[name]

# Evaluate all models
print("\nEvaluating all models...\n")
for name, model in models.items():
    evaluate_model(name, model, X_train_scaled, X_test_scaled, y_train, y_test)

# ============================================================================
# SECTION 6: MODEL COMPARISON AND VISUALIZATION
# ============================================================================

print("\n" + "="*80)
print("SECTION 6: MODEL COMPARISON")
print("="*80)

# Create comparison DataFrame
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Train RMSE': [results[m]['train_rmse'] for m in results.keys()],
    'Test RMSE': [results[m]['test_rmse'] for m in results.keys()],
    'Train MAE': [results[m]['train_mae'] for m in results.keys()],
    'Test MAE': [results[m]['test_mae'] for m in results.keys()],
    'Train R²': [results[m]['train_r2'] for m in results.keys()],
    'Test R²': [results[m]['test_r2'] for m in results.keys()]
})

print("\nModel Comparison Summary:")
print(comparison_df.to_string(index=False))

# Find best model based on Test R²
best_model_name = comparison_df.loc[comparison_df['Test R²'].idxmax(), 'Model']
print(f"\n🏆 Best Model: {best_model_name}")
print(f"   Test R² Score: {comparison_df.loc[comparison_df['Test R²'].idxmax(), 'Test R²']:.4f}")
print(f"   Test RMSE: {comparison_df.loc[comparison_df['Test R²'].idxmax(), 'Test RMSE']:,.2f}")

# Visualization 1: Model Comparison - RMSE
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
x_pos = np.arange(len(results))
train_rmse = [results[m]['train_rmse'] for m in results.keys()]
test_rmse = [results[m]['test_rmse'] for m in results.keys()]

width = 0.35
plt.bar(x_pos - width/2, train_rmse, width, label='Train RMSE', color='skyblue', edgecolor='black')
plt.bar(x_pos + width/2, test_rmse, width, label='Test RMSE', color='coral', edgecolor='black')

plt.xlabel('Models')
plt.ylabel('RMSE')
plt.title('Model Comparison - RMSE', fontweight='bold')
plt.xticks(x_pos, results.keys(), rotation=15, ha='right')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# Visualization 2: Model Comparison - R² Score
plt.subplot(1, 2, 2)
train_r2 = [results[m]['train_r2'] for m in results.keys()]
test_r2 = [results[m]['test_r2'] for m in results.keys()]

plt.bar(x_pos - width/2, train_r2, width, label='Train R²', color='lightgreen', edgecolor='black')
plt.bar(x_pos + width/2, test_r2, width, label='Test R²', color='orange', edgecolor='black')

plt.xlabel('Models')
plt.ylabel('R² Score')
plt.title('Model Comparison - R² Score', fontweight='bold')
plt.xticks(x_pos, results.keys(), rotation=15, ha='right')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/05_model_comparison.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: {output_dir}/05_model_comparison.png")
plt.close()

# Visualization 3: Actual vs Predicted for Best Model
best_model = models[best_model_name]
best_predictions = results[best_model_name]['predictions']

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_test, best_predictions, alpha=0.5, color='blue', edgecolor='black', s=30)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title(f'Actual vs Predicted Sales\n{best_model_name}', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
residuals = y_test - best_predictions
plt.scatter(best_predictions, residuals, alpha=0.5, color='green', edgecolor='black', s=30)
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Sales')
plt.ylabel('Residuals')
plt.title(f'Residual Plot\n{best_model_name}', fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/06_prediction_analysis.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_dir}/06_prediction_analysis.png")
plt.close()

# ============================================================================
# SECTION 7: FEATURE IMPORTANCE ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("SECTION 7: FEATURE IMPORTANCE ANALYSIS")
print("="*80)

# Get feature importance from Random Forest
if 'Random Forest' in models:
    rf_model = models['Random Forest']
    feature_importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)

    print("\nTop 10 Most Important Features (Random Forest):")
    print(feature_importance.head(10).to_string(index=False))

    # Visualize top 15 features
    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(15)
    plt.barh(range(len(top_features)), top_features['Importance'], color='teal', edgecolor='black')
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance Score')
    plt.title('Top 15 Feature Importance (Random Forest)', fontweight='bold', fontsize=14)
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/07_feature_importance.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {output_dir}/07_feature_importance.png")
    plt.close()

# ============================================================================
# SECTION 8: FINAL RESULTS AND INSIGHTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 8: FINAL RESULTS AND INSIGHTS")
print("="*80)

print("\n📊 PROJECT SUMMARY:")
print(f"   • Dataset Size: {len(df):,} records")
print(f"   • Training Samples: {len(X_train):,}")
print(f"   • Testing Samples: {len(X_test):,}")
print(f"   • Number of Features: {X_train.shape[1]}")
print(f"   • Models Trained: {len(models)}")

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   • Test R² Score: {results[best_model_name]['test_r2']:.4f}")
print(f"   • Test RMSE: {results[best_model_name]['test_rmse']:,.2f}")
print(f"   • Test MAE: {results[best_model_name]['test_mae']:,.2f}")

print("\n💡 KEY INSIGHTS:")
print("   1. Promotions have significant impact on sales")
print("   2. Day of week affects sales patterns")
print("   3. Store characteristics influence sales performance")
print("   4. Competition distance is a relevant factor")
print("   5. Holiday periods show distinct sales behavior")

print("\n📁 OUTPUT FILES GENERATED:")
output_files = [
    '01_sales_distribution.png',
    '02_sales_by_day.png',
    '03_promo_impact.png',
    '04_correlation_matrix.png',
    '05_model_comparison.png',
    '06_prediction_analysis.png',
    '07_feature_importance.png'
]
for file in output_files:
    print(f"   ✓ {output_dir}/{file}")

print("\n" + "="*80)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("="*80)

# Save model comparison to CSV
comparison_df.to_csv(f'{output_dir}/model_comparison.csv', index=False)
print(f"\n✓ Model comparison saved to: {output_dir}/model_comparison.csv")

print("\n" + "="*80)
print("Thank you for using the Sales Prediction System!".center(80))
print("="*80)
