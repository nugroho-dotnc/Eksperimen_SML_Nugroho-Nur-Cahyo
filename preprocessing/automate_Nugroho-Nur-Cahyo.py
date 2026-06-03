import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import os

def load_data():
    wine = load_wine()
    df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
    df['target'] = wine.target
    return df

def run_preprocessing():
    # 1. Load Data
    print("Loading data...")
    df = load_data()
    
    # Simpan raw data
    raw_path = os.path.join(os.path.dirname(__file__), '..', 'wine_raw.csv')
    df.to_csv(raw_path, index=False)
    
    # 2. Preprocessing
    print("Preprocessing data...")
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Imputasi & Scaling
    imputer = SimpleImputer(strategy='mean')
    scaler = StandardScaler()
    
    X_imputed = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_imputed)
    
    # Gabung kembali
    df_preprocessed = pd.DataFrame(X_scaled, columns=X.columns)
    df_preprocessed['target'] = y.values
    
    # Simpan data preprocessed
    prep_path = os.path.join(os.path.dirname(__file__), 'wine_preprocessing.csv')
    df_preprocessed.to_csv(prep_path, index=False)
    print("Preprocessing selesai!")

if __name__ == "__main__":
    run_preprocessing()
