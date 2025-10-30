from src.preprocess import load_data
from src.train_model import train_linear_model
from src.evaluate import evaluate_model

def main():
    df = load_data('data/insurance.csv')
    model, X_test, y_test, y_pred = train_linear_model(df)
    evaluate_model(y_test, y_pred, model)

if __name__ == "__main__":
    main()
