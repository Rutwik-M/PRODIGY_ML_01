import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

sns.set(style="whitegrid")

def load_and_explore_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Data Loaded Successfully: {df.shape}")
        
        cols_to_use = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'SalePrice']
        df_subset = df[cols_to_use]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(df_subset.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Feature Correlation Matrix")
        plt.savefig('1_correlation_matrix.png')
        plt.close()
        
        sns.pairplot(df_subset, diag_kind='kde')
        plt.savefig('2_pairplot.png')
        plt.close()
        
        return df_subset
    except FileNotFoundError:
        print("❌ Error: 'train.csv' not found. Please download it from Kaggle.")
        return None

def build_pipeline():
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, ['GrLivArea', 'BedroomAbvGr', 'FullBath'])
        ])

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    
    return model

def evaluate_model(model, X_test, y_test, y_pred):
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- 📊 Model Performance ---")
    print(f"Mean Squared Error (MSE): {mse:,.2f}")
    print(f"R^2 Score: {r2:.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, color='b')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs. Predicted House Prices")
    plt.savefig('3_prediction_accuracy.png')
    plt.close()
    
    print("\n✅ All plots saved to current directory as PNG files.")

def interactive_prediction(model):
    print("\n--- 🏠 Interactive Price Predictor ---")
    print("Enter the details of the house to get an estimated price.")
    
    try:
        sq_ft = float(input("Enter Square Footage (e.g., 2000): "))
        bedrooms = int(input("Enter Number of Bedrooms (e.g., 3): "))
        bathrooms = int(input("Enter Number of Bathrooms (e.g., 2): "))
        
        input_data = pd.DataFrame({
            'GrLivArea': [sq_ft],
            'BedroomAbvGr': [bedrooms],
            'FullBath': [bathrooms]
        })
        
        prediction = model.predict(input_data)[0]
        print(f"\n💰 Estimated House Price: ${prediction:,.2f}")
        
    except ValueError:
        print("❌ Invalid input. Please enter numbers only.")

def main():
    df = load_and_explore_data('train.csv')
    
    if df is not None:
        X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath']]
        y = df['SalePrice']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = build_pipeline()
        model.fit(X_train, y_train)
        print("\n✅ Model Trained Successfully")
        
        y_pred = model.predict(X_test)
        evaluate_model(model, X_test, y_test, y_pred)
        
        user_input = input("\nDo you want to predict a custom house price? (yes/no): ").lower()
        if user_input == 'yes':
            interactive_prediction(model)

if __name__ == "__main__":
    main()