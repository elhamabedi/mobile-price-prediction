# Mobile Phone Price Prediction with Linear Regression

This project implements a **Linear Regression** model to predict the price of mobile phones based on their technical specifications and brand information. Using a dataset from **Digikala**, the model learns the relationship between features like processor, RAM, battery capacity, and the final price.

The core algorithm is built from scratch using **Pseudo-Inverse (Normal Equation)** with regularization.

## Project Objective

Build a baseline predictive model to estimate a mobile phone's price given its features. This is a classic **regression problem** minimizing **Mean Squared Error (MSE)** between predicted and actual prices.

## Dataset Features

The dataset (`digikala-mobile.csv`) contains various mobile phone specifications:

| Category | Features |
| :--- | :--- |
| **Brand & Model** | `brand_name`, `model`, `processor_brand` |
| **Performance** | `ram_capacity`, `internal_memory`, `num_cores`, `processor_speed` |
| **Camera** | `num_rear_cameras`, `primary_camera_rear`, `primary_camera_front` |
| **Battery** | `battery_capacity`, `fast_charging_available`, `fast_charging` |
| **Display** | `screen_size`, `refresh_rate`, `resolution_height`, `resolution_width` |
| **Other** | `5G_or_not`, `os`, `avg_rating` |

**Target Variable:** `price`

## Methodology: Linear Regression via Pseudo-Inverse

### Mathematical Foundation

Optimal parameters `θ` found by solving the normal equation:

**`θ = (Xᵀ · X)⁻¹ · Xᵀ · y`**

To handle non-invertible matrices, we use the **Pseudo-Inverse (`X⁺`)** with regularization:

**`X⁺ = (Xᵀ · X + λI)⁻¹ · Xᵀ`**

**`θ = X⁺ · y`**

Where:
- `X` = Feature matrix
- `y` = Target vector (`price`)
- `λ` = Regularization term (`1e-5`)
- `I` = Identity matrix

## Implementation Pipeline

1. **Data Loading** - Load CSV using pandas
2. **Preprocessing**:
   - One-Hot Encoding for categorical columns
   - Mean imputation for missing values
   - Add bias term (column of ones)
3. **Feature Scaling** - MinMaxScaler (range [0, 1])
4. **Train-Test Split** - 80% training, 20% testing
5. **Model Training** - Compute `θ` using Pseudo-Inverse
6. **Evaluation** - MSE calculation + scatter plot visualization

### Key Parameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `test_size` | 0.2 | 20% for testing |
| `random_state` | 42 | Reproducibility |
| `λ` (Lambda) | `1e-5` | Regularization |
| `Scaler` | `MinMaxScaler` | Normalize to [0,1] |

## Results

### Mean Squared Error (MSE)
**`231,604,549.85`**

### Sample Predictions

| Predicted Price | Actual Price | Error |
| :--- | :--- | :--- |
| 74,015.19 | 79,999 | -5,983.81 |
| 8,479.71 | 19,990 | -11,510.29 |
| 54,750.10 | 59,999 | -5,248.90 |
| 17,456.34 | 15,990 | +1,466.34 |
| 39,517.34 | 36,000 | +3,517.34 |

### Actual vs Predicted Scatter Plot

The notebook generates a scatter plot comparing predicted vs actual prices with a perfect prediction reference line (`x = y`).


<img src="assets/output.png"/>

## Project Structure
```
mobile-price-prediction/
│
├── data/
│ └── digikala-mobile.csv 
├── code.ipynb 
└── README.md 
```
---
**Mathematics for Data Science Homework** | *Linear Regression from Scratch with Pseudo-Inverse*

