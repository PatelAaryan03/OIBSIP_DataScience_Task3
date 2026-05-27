import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import numpy as np


def load_and_preprocess(path: Path):
    df = pd.read_csv(path)
    if 'Year' in df.columns:
        df['Age'] = 2020 - df['Year']
        df = df.drop(columns=['Year'])
    if 'Car_Name' in df.columns:
        df = df.drop(columns=['Car_Name'])
    df = pd.get_dummies(df, drop_first=True)
    X = df.drop(columns=['Selling_Price'])
    y = df['Selling_Price']
    return train_test_split(X, y, test_size=0.2, random_state=42)


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5


def main():
    root = Path(__file__).resolve().parents[1]
    data_path = root / 'data' / 'car data.csv'
    out_dir = root / 'models'
    out_dir.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_preprocess(data_path)

    param_dist = {
        'n_estimators': [100, 200, 300, 400],
        'max_depth': [None, 5, 10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['auto', 'sqrt', 'log2']
    }

    rf = RandomForestRegressor(random_state=42)
    rnd = RandomizedSearchCV(rf, param_dist, n_iter=20, cv=4, scoring='r2', n_jobs=-1, random_state=42, verbose=1)
    print('Starting randomized search...')
    rnd.fit(X_train, y_train)
    print('Best params:', rnd.best_params_)

    best = rnd.best_estimator_
    preds = best.predict(X_test)
    print('R2:', r2_score(y_test, preds))
    print('MAE:', mean_absolute_error(y_test, preds))
    print('RMSE:', rmse(y_test, preds))

    joblib.dump({'model': best, 'features': list(X_train.columns)}, out_dir / 'best_model_tuned.pkl')
    print('Saved tuned model to models/best_model_tuned.pkl')


if __name__ == '__main__':
    main()
