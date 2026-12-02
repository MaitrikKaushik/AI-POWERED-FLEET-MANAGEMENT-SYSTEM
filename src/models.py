"""Regression model definitions and evaluation utilities."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def build_models():
    return {
        "Linear Regression": LinearRegression(),
        "Polynomial Regression": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
        ),
        "KNN Regression": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "SVR (RBF)": make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=10, epsilon=0.1)
        ),
    }

def metric_row(name, actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "Algorithm": name,
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2 Score": r2_score(actual, predicted),
    }

def compare_models(X_train, y_train, X_test, y_test):
    fitted, predictions, rows = {}, {}, []
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        predictions[name] = pred
        rows.append(metric_row(name, y_test, pred))
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return results, fitted, predictions

def train_linear_regression(X_train, y_train, X_test, y_test):
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, pred, metric_row("Linear Regression", y_test, pred)
