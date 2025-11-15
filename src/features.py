"""
Módulo de ingeniería de características
Funciones para crear nuevas variables y preparar datos para modelado
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib


def create_features(df):
    """
    Crea nuevas características derivadas del dataset.
    
    Args:
        df (pd.DataFrame): Dataset con características originales
        
    Returns:
        pd.DataFrame: Dataset con características adicionales
    """
    df = df.copy()
    
    # age_group: Categorización de edad
    bins = [0, 40, 55, 200]
    labels = ['<40', '40-55', '>55']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)
    print(f"Variable 'age_group' creada con categorías: {labels}")
    
    # risk_score: Puntuación de riesgo basada en variables clínicas
    # Normaliza variables clave y crea un score ponderado
    risk_cols = ['chol', 'trestbps', 'thalach', 'oldpeak']
    
    # Verificar que las columnas existen
    available_cols = [col for col in risk_cols if col in df.columns]
    
    if len(available_cols) == len(risk_cols):
        # Normalizar entre 0 y 1
        df_norm = (df[risk_cols] - df[risk_cols].min()) / (df[risk_cols].max() - df[risk_cols].min())
        
        # Score ponderado
        # Mayor colesterol = mayor riesgo
        # Mayor presión = mayor riesgo
        # Menor frecuencia cardíaca máxima = mayor riesgo (por eso se invierte)
        # Mayor depresión ST = mayor riesgo
        df['risk_score'] = (
            0.35 * df_norm['chol'] + 
            0.35 * df_norm['trestbps'] + 
            0.20 * (1 - df_norm['thalach']) + 
            0.10 * df_norm['oldpeak']
        )
        print("Variable 'risk_score' creada como combinación ponderada de factores de riesgo")
    else:
        print(f"Advertencia: No se pudo crear 'risk_score'. Columnas faltantes: {set(risk_cols) - set(available_cols)}")
    
    # Interacción: edad y presión arterial
    if 'age' in df.columns and 'trestbps' in df.columns:
        df['age_bp_interaction'] = df['age'] * df['trestbps'] / 1000
        print("Variable de interacción 'age_bp_interaction' creada")
    
    return df


def preprocess_for_model(df, scaler_path=None, fit_scaler=True):
    """
    Prepara el dataset para modelado: codificación y escalado.
    
    Args:
        df (pd.DataFrame): Dataset con todas las características
        scaler_path (str): Ruta para guardar/cargar el scaler
        fit_scaler (bool): Si True, ajusta un nuevo scaler; si False, carga uno existente
        
    Returns:
        tuple: (X, y, scaler) - Características, target y objeto scaler
    """
    df = df.copy()
    
    # Identificar columnas categóricas
    cat_cols = []
    potential_cat = ['cp', 'restecg', 'slope', 'thal', 'age_group', 'sex', 'fbs', 'exang', 'ca']
    
    for col in potential_cat:
        if col in df.columns:
            cat_cols.append(col)
    
    print(f"Columnas categóricas identificadas: {cat_cols}")
    
    # One-hot encoding para variables categóricas
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    print(f"One-hot encoding aplicado. Nuevas columnas: {df_encoded.shape[1] - df.shape[1] + len(cat_cols)}")
    
    # Separar X e y
    if 'target' not in df_encoded.columns:
        raise ValueError("La columna 'target' no está presente en el dataset")
    
    X = df_encoded.drop(columns=['target'])
    y = df_encoded['target'].astype(int)
    
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Distribución de y: {y.value_counts().to_dict()}")
    
    # Escalado de variables numéricas
    numeric_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    if fit_scaler:
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
        print(f"StandardScaler ajustado y aplicado a {len(numeric_cols)} columnas numéricas")
        
        # Guardar scaler si se proporciona ruta
        if scaler_path:
            joblib.dump(scaler, scaler_path)
            print(f"Scaler guardado en: {scaler_path}")
    else:
        if scaler_path:
            scaler = joblib.load(scaler_path)
            X[numeric_cols] = scaler.transform(X[numeric_cols])
            print(f"Scaler cargado desde: {scaler_path}")
        else:
            raise ValueError("Se debe proporcionar scaler_path cuando fit_scaler=False")
    
    return X, y, scaler


def get_feature_names(X):
    """
    Obtiene los nombres de todas las características.
    
    Args:
        X (pd.DataFrame): Dataset de características
        
    Returns:
        list: Lista de nombres de características
    """
    return X.columns.tolist()


def save_processed_data(X, y, output_path):
    """
    Guarda los datos procesados.
    
    Args:
        X (pd.DataFrame): Características
        y (pd.Series): Target
        output_path (str): Ruta de salida
    """
    df_processed = X.copy()
    df_processed['target'] = y
    df_processed.to_csv(output_path, index=False)
    print(f"Datos procesados guardados en: {output_path}")


if __name__ == "__main__":
    # Prueba del módulo
    print("=== Prueba del módulo de ingeniería de características ===\n")
    
    from data_preprocess import load_data, clean_data
    
    # Cargar y limpiar datos
    df = load_data("data/heart.csv")
    df = clean_data(df)
    
    # Crear características
    print("\n=== Creando nuevas características ===")
    df_featured = create_features(df)
    
    print(f"\nDataset con nuevas características: {df_featured.shape}")
    print(f"Nuevas columnas: {[col for col in df_featured.columns if col not in df.columns]}")
    
    # Preprocesar para modelado
    print("\n=== Preprocesando para modelado ===")
    X, y, scaler = preprocess_for_model(df_featured, scaler_path="models/scaler.pkl", fit_scaler=True)
    
    print(f"\nX final shape: {X.shape}")
    print(f"y final shape: {y.shape}")
    print(f"\nPrimeras columnas de X: {X.columns[:10].tolist()}")
    
    # Guardar datos procesados
    save_processed_data(X, y, "data/heart_processed.csv")
