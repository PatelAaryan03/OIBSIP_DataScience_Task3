import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    data_path = root / 'data' / 'car data.csv'
    out_dir = root / 'reports' / 'figures'
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    print('Data shape:', df.shape)
    print(df.describe(include='all'))

    # Age feature
    if 'Year' in df.columns:
        df['Age'] = 2020 - df['Year']

    # Histograms for numeric columns
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    for col in num_cols:
        plt.figure(figsize=(6,4))
        sns.histplot(df[col].dropna(), kde=True)
        plt.title(col)
        plt.tight_layout()
        plt.savefig(out_dir / f'{col}_hist.png')
        plt.close()

    # Pairplot of selected features
    selected = ['Selling_Price','Present_Price','Driven_kms']
    selected = [c for c in selected if c in df.columns]
    if selected:
        sns.pairplot(df[selected])
        plt.savefig(out_dir / 'pairplot_selected.png')

    print('Figures saved to', out_dir)


if __name__ == '__main__':
    main()
