# Insurance Cost Prediction using Linear Regression

## 1. Project Overview
This project predicts **medical insurance charges** based on individual attributes such as **age, gender, BMI, number of children, smoking status, and region**.  
It demonstrates a complete **machine learning workflow** — from data preprocessing to model training, evaluation, and visualization — implemented in **Python** using **Linear Regression**.


## 2. Objectives
- Understand how demographic and lifestyle factors influence insurance costs.  
- Apply Linear Regression to predict continuous target variables.  
- Evaluate model accuracy and visualize prediction performance.  
- Structure a machine learning project professionally for deployment or academic submission.


## 3. Dataset Information
**Source:** [Kaggle - Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)  
**Total Records:** 1338  
**Target Variable:** `charges` (Medical insurance cost)


**Features Used:**
| Feature | Description |
|----------|--------------|
| age | Age of the insured person |
| sex | Gender (male/female) |
| bmi | Body Mass Index |
| children | Number of dependents |
| smoker | Smoking habit (yes/no) |
| region | Residential region |
| charges | Insurance cost (target variable) |



## 4. Tools and Libraries
| Category | Libraries/Tools |
|-----------|----------------|
| Programming Language | Python 3 |
| Libraries | pandas, numpy, scikit-learn, matplotlib, seaborn |
| IDE | Visual Studio Code |
| Version Control | Git & GitHub |


## 5. Project Structure
Insurance-Cost-Prediction/
│
├── data/
│ └── insurance.csv # Dataset file
│
├── src/
│ ├── preprocess.py # Data preprocessing functions
│ └── evaluate.py # Model evaluation and plotting
│
├── results/
│ ├── regression_line.png # Actual vs Predicted graph
│ └── residual_plot.png # Residual distribution
│
├── main.py # Main script
├── requirement.txt # Required dependencies
└── README.md # Project documentation
## 6. Model Implementation
- **Algorithm:** Linear Regression  
- **Train-Test Split:** 80% training / 20% testing  
- **Encoding:** One-Hot Encoding for categorical variables  
- **Evaluation Metrics:** R² Score, MSE, RMSE, MAE


### Model Performance:
| Metric | Value |
|---------|--------|
| R² Score | 0.7836 |
| MSE | 33,596,915.85 |
| RMSE | 5796.28 |
| MAE | 4181.19 |


## 7. Visualization Outputs
The following plots are generated automatically and stored in the **`results/`** folder:
- **Residual Distribution Plot:** Shows the distribution of prediction errors.
- **Actual vs Predicted Plot:** Displays how well the model fits actual insurance costs.


## 8. How to Run the Project
### Step 1: Clone the Repository
```bash
git clone https://github.com/Rithish5/Insurance-Cost-Prediction.git
cd Insurance-Cost-Prediction

### Step 2: Install Required Libraries
pip install -r requirement.txt

Step 3: Run the Model
python main.py

Step 4: View Results

Performance metrics are displayed in the terminal.

Plots are saved automatically in the results/ folder.

9. Future Improvements

Experiment with Random Forest and Gradient Boosting for better accuracy.

Build a Streamlit web app for user-based prediction.

Perform feature importance analysis.

Add cross-validation and hyperparameter tuning.

10. Author

Rithish S S
Sri Ramakrishna Engineering College, Coimbatore
GitHub: Rithish5

11. License

This project is licensed under the MIT License.
You are free to use, modify, and distribute it with proper credit.

12. References

Kaggle: https://www.kaggle.com/datasets/mirichoi0218/insurance

Scikit-learn Documentation: https://scikit-learn.org/

Matplotlib & Seaborn Visualization Guides