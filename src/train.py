import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

try:
    import xgboost as xgb
    _HAS_XGBOOST = True
except Exception:
    _HAS_XGBOOST = False


def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Create age feature
    if 'Year' in df.columns:
        df['Age'] = 2020 - df['Year']
        df = df.drop(columns=['Year'])
    # Drop name column
    if 'Car_Name' in df.columns:
        df = df.drop(columns=['Car_Name'])
    # One-hot encode categoricals
    df = pd.get_dummies(df, drop_first=True)
    return df


def split_features(df: pd.DataFrame):
    X = df.drop(columns=['Selling_Price'])
    y = df['Selling_Price']
    return train_test_split(X, y, test_size=0.2, random_state=42)


def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    return {
        'MAE': mean_absolute_error(y_test, preds),
        'MSE': mean_squared_error(y_test, preds),
        'RMSE': mean_squared_error(y_test, preds) ** 0.5,
        'R2': r2_score(y_test, preds)
    }


def main():
    root = Path(__file__).resolve().parents[1]
    data_path = root / 'data' / 'car data.csv'
    out_dir = root / 'models'
    out_dir.mkdir(exist_ok=True)

    print('Loading data...')
    df = load_data(data_path)
    print('Preprocessing...')
    df = preprocess(df)
    X_train, X_test, y_train, y_test = split_features(df)

    results = {}
    has_xgboost = _HAS_XGBOOST

    print('Training LinearRegression...')
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    results['LinearRegression'] = evaluate_model(lr, X_test, y_test)

    print('Training RandomForestRegressor...')
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    results['RandomForest'] = evaluate_model(rf, X_test, y_test)

    if has_xgboost:
        try:
            print('Training XGBoost Regressor...')
            xgbr = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=200, random_state=42, n_jobs=-1)
            xgbr.fit(X_train, y_train)
            results['XGBoost'] = evaluate_model(xgbr, X_test, y_test)
        except Exception as e:
            print('XGBoost training skipped due to error:', e)
            has_xgboost = False
    else:
        print('XGBoost not available in environment; skipping XGBoost training.')

    print('\nEvaluation results:')
    for name, metrics in results.items():
        print(f"{name}: R2={metrics['R2']:.4f}, MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")

    best_name = max(results.keys(), key=lambda k: results[k]['R2'])
    model_map = {'LinearRegression': lr, 'RandomForest': rf}
    if 'XGBoost' in results and has_xgboost:
        model_map['XGBoost'] = xgbr
    best_model = model_map[best_name]

    model_path = out_dir / 'best_model.pkl'
    joblib.dump({'model': best_model, 'features': list(X_train.columns)}, model_path)
    print(f'Best model: {best_name} saved to {model_path}')


if __name__ == '__main__':
    main()
