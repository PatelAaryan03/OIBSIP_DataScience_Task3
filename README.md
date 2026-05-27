# OIBSIP_DataScience_Task3

Car price prediction is one of the major research areas in machine learning. This repository contains a complete workflow to train, tune, and serve a model that predicts the selling price of a used car.

**Project Overview**

- Goal: Train and evaluate regression models to predict used car selling price (in lakhs) from vehicle attributes such as year, present price, kilometers driven, fuel type, seller type, transmission, and owners.
- Output: A serialized model artifact saved to `models/best_model.pkl` (baseline) and `models/best_model_tuned.pkl` (tuned RandomForest).

**Features**

- Data preprocessing: derives `Age` from `Year`, drops non-informative columns, and one-hot encodes categorical variables.
- Baseline models: Linear Regression and RandomForest. XGBoost is attempted if the environment supports it.
- Hyperparameter tuning: Randomized search for RandomForest in `src/tune.py` producing a tuned model.
- EDA: basic histograms and pairplots saved to `reports/figures` via `src/eda.py`.
- Serving: Streamlit demo at `src/app.py` for interactive predictions.

**Technologies used**

- Python 3.10+ (tested with system Python 3.14 in this workspace)
- pandas, numpy for data handling
- scikit-learn for modeling and evaluation
- xgboost (optional; requires libomp on macOS)
- joblib for model persistence
- streamlit for the demo UI
- matplotlib and seaborn for EDA plots

**Dataset info**

- Location: `data/car data.csv` (301 rows × 9 columns in this workspace)
- Key columns:
	- `Car_Name` — model name (dropped during training)
	- `Year` — year of manufacture (converted to `Age`)
	- `Selling_Price` — target variable (lakhs)
	- `Present_Price` — current showroom price (lakhs)
	- `Driven_kms` — kilometers driven
	- `Fuel_Type`, `Seller_type`, `Transmission` — categorical features
	- `Owner` — number of previous owners

**Quickstart**

1. Create and activate virtual environment (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirments.txt
```

2. Train models and save the best model:

```bash
python src/train.py
```

3. Optional: run hyperparameter tuning (longer):

```bash
python src/tune.py
```

4. Run the Streamlit demo:

```bash
streamlit run src/app.py
```

Model artifacts are saved to the `models/` directory after training.

If you want XGBoost support on macOS, install OpenMP runtime:

```bash
brew install libomp
pip install xgboost
```


