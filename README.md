# 🏠 House Price Prediction (Prodigy InfoTech Task-01)

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

## 📌 Project Overview
This repository contains the solution for **Task-01** of the Prodigy InfoTech Machine Learning Internship. The goal was to implement a **Linear Regression model** to predict house prices based on square footage, number of bedrooms, and number of bathrooms.

Instead of a basic implementation, this project features a **production-ready Scikit-Learn Pipeline** to handle preprocessing automatically and includes an **interactive CLI** for real-time user predictions.

## 🚀 Key Features
- **📊 Automated EDA:** Automatically generates and saves correlation heatmaps and pairplots to understand data distribution.
- **🛠️ Scikit-Learn Pipeline:** Encapsulates `SimpleImputer` (for missing values) and `StandardScaler` (for feature scaling) within the model to prevent data leakage.
- **🤖 Interactive Inference:** A command-line interface allowing users to input their own house details and get a price prediction instantly.
- **📈 Visual Evaluation:** Saves "Actual vs Predicted" regression plots to visualize model performance.

## 📂 Dataset
The dataset used is the famous [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) from Kaggle.
* **train.csv**: Used for training and testing the model.

## 🛠️ Tech Stack
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn

## ⚙️ Installation & Usage

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd PRODIGY_ML_01
    ```
2. **Install dependencies**
    ```bash
    python house_price_prediction.py
    ```
## 📊 Results & Visualizations
Running the script automatically generates the following insights in the project folder:

###1. Feature Correlation Matrix
Saved as: `1_correlation_matrix.png` (Visualizes how strongly features like Square Footage correlate with Sale Price)

###2. Actual vs. Predicted Prices
Saved as: `3_prediction_accuracy.png` (The closer the blue dots are to the red dashed line, the more accurate the model)

## 🧠 Code Structure
    
    # Key Pipeline Architecture used in the project
    model = Pipeline(steps=[
        ('preprocessor', preprocessor), # Handles Imputation & Scaling
        ('regressor', LinearRegression()) # The Core Model
    ])
    