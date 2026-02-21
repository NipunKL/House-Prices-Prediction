House Prices Prediction Project

What this project does

This project predicts house sale prices using the **Kaggle House Prices dataset**
Source: Kaggle — *House Prices: Advanced Regression Techniques*

* 81 input features
* Target: **SalePrice**
* Data is right-skewed (most prices are lower, few are very high)

The goal was simple:
Build clean, reliable machine learning pipelines like you would in a real production setup.

---

## Project Structure

project/
│
├── data/
├── notebooks/
|__ results/
└── README.md

# How the project works

## 1️⃣ Train-Test Split (Before Anything Else)

To avoid data leakage:

```python
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]
```

* Target separated first
* Train-test split created before preprocessing
* All preprocessing decisions based only on training data

This prevents one of the most common ML mistakes.

---

## 2️⃣ Data Exploration (EDA)

Before cleaning anything, the dataset was studied carefully.

### Checked:

* Dataset shape
* Column types (numerical vs categorical)
* Missing values (`df.info()`)
* Statistical summary (`df.describe()`)

### Found:

* Strong predictors like:

  * `OverallQual`
  * `GrLivArea`
* Clear right skew in SalePrice
* A few outliers

---

## 3️⃣ Missing Value Strategy (Based on Meaning)

Missing values were not treated blindly.

### Case A — Feature truly absent

Filled with:

"None"

Example: No garage, no basement.

### Case B — Missing but should exist

Filled using:

Mode

### Case C — Numerical missing values

Filled using:

Median

---

## 4️⃣ Feature Engineering

New features were created to better represent real housing data.

### Final Engineered Features

* **TotalLivingArea** = `GrLivArea + TotalBsmtSF`
* **HouseAge** = `YrSold - YearBuilt`
* **TotalBathrooms**
* **HasGarage** (binary indicator)

Two extreme outliers were removed
(very large houses with unusually low prices).

---

## 5️⃣ Handling Categorical Variables

### For Linear Models

* **Ordinal features** manually mapped
  Example:

  ```
  Po < Fa < TA < Gd < Ex
  ```

* **Nominal features** → One-Hot Encoding
  (`handle_unknown='ignore'`)

---

### For Tree Models

* Used **Ordinal Encoding**
* Explicitly told the model which columns are categorical
* No scaling required
* Target not log transformed

This alone significantly improved RMSE.

---

## 6️⃣ Handling Skewness

Many numerical features were right-skewed.

Applied:

```
log1p(x) = log(1 + x)
```

Why?

* Handles zero values
* Reduces impact of extreme values

The target variable (SalePrice) was also log-transformed for linear models.

Predictions reversed using:

```python
np.expm1(predictions)
```

---

# Modeling

## Linear Models

* Ridge
* Lasso
* **ElasticNet** (best linear model)

Used:

* `TransformedTargetRegressor`
* `PowerTransformer`
* Custom `FunctionTransformer` logic

---

## Tree-Based Models

* Random Forest
* HistGradientBoosting
* Gradient Boosting

Best tree performance came from:

**Gradient Boosting**

---

# Cross Validation

Used:

* **5-Fold K-Fold**
* Shuffling enabled

No lucky splits. Stable evaluation.

---

# Current Model Leaderboard (Log Target)

| Model                | CV RMSE |
| -------------------- | ------- |
| ElasticNet           | ~0.112  |
| Gradient Boosting    | ~0.117  |
| HistGradientBoosting | ~0.123  |
| Random Forest        | ~0.132  |

👉 Surprisingly, **regularized linear models outperform tree models** on this dataset.

---

# Final Model (Blended)

Final submission uses weighted blending:

* **30% ElasticNet**
* **70% HistGradientBoosting**

Why?

* Linear model → stable predictions
* Tree model → captures complex patterns
* Blend → better generalization

Final submission files:

```
blended_submission7.csv
blended_submission19.csv
```

Both achieved:

```
RMSE: 0.12480
```

---

# How to Set It Up

1. Clone the repo
2. Download dataset from Kaggle
3. Place CSV files inside `/data`
4. Install dependencies

# How to Use It

1. Run preprocessing + training notebook
2. Models train using cross-validation
3. Generate predictions
4. Submission file is saved as CSV

