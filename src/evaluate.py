import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def evaluate_model(y_test, y_pred, model):
    print("--- MODEL PERFORMANCE ---")
    print("R² Score:", r2_score(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("MAE:", mean_absolute_error(y_test, y_pred))

    # ✅ Ensure results folder exists
    os.makedirs("results", exist_ok=True)

    # Residuals plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8,5))
    sns.histplot(residuals, kde=True, color='skyblue')
    plt.title("Residual Distribution")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("results/residual_plot.png")
    plt.close()

    # Actual vs Predicted plot
    plt.figure(figsize=(8,5))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='purple')
    plt.xlabel("Actual Charges")
    plt.ylabel("Predicted Charges")
    plt.title("Actual vs Predicted Insurance Charges")
    # ✅ Add regression line
    sns.lineplot(x=y_test, y=y_test, color='red', label='Perfect Prediction')
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/regression_line.png")
    plt.close()
