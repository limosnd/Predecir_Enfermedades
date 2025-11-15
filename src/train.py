"""
Módulo de entrenamiento de modelos
Implementa SMOTE, GridSearchCV y entrenamiento de múltiples modelos
"""

import numpy as np
import pandas as pd
import joblib
import json
import time
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Advertencia: XGBoost no está disponible. Se omitirá este modelo.")


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Divide los datos en conjuntos de entrenamiento y prueba.
    
    Args:
        X (pd.DataFrame): Características
        y (pd.Series): Target
        test_size (float): Proporción del conjunto de prueba
        random_state (int): Semilla para reproducibilidad
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"División de datos completada:")
    print(f"  Entrenamiento: {X_train.shape[0]} muestras ({(1-test_size)*100:.0f}%)")
    print(f"  Prueba: {X_test.shape[0]} muestras ({test_size*100:.0f}%)")
    print(f"  Distribución en entrenamiento: {dict(pd.Series(y_train).value_counts())}")
    print(f"  Distribución en prueba: {dict(pd.Series(y_test).value_counts())}")
    
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, random_state=42):
    """
    Aplica SMOTE para balancear el conjunto de entrenamiento.
    
    Args:
        X_train (pd.DataFrame): Características de entrenamiento
        y_train (pd.Series): Target de entrenamiento
        random_state (int): Semilla para reproducibilidad
        
    Returns:
        tuple: (X_resampled, y_resampled)
    """
    print("\n=== Aplicando SMOTE ===")
    print(f"Distribución original: {dict(pd.Series(y_train).value_counts())}")
    
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    
    print(f"Distribución después de SMOTE: {dict(pd.Series(y_res).value_counts())}")
    print(f"Nuevas muestras generadas: {X_res.shape[0] - X_train.shape[0]}")
    
    return X_res, y_res


def train_baseline_logistic(X_train, y_train, model_path=None):
    """
    Entrena modelo baseline de regresión logística.
    
    Args:
        X_train: Características de entrenamiento
        y_train: Target de entrenamiento
        model_path (str): Ruta para guardar el modelo
        
    Returns:
        tuple: (modelo, tiempo_entrenamiento)
    """
    print("\n=== Entrenando Regresión Logística (Baseline) ===")
    
    start_time = time.time()
    
    lr = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')
    lr.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    
    # Cross-validation
    cv_scores = cross_val_score(lr, X_train, y_train, cv=5, scoring='roc_auc')
    
    print(f"Entrenamiento completado en {training_time:.2f} segundos")
    print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    if model_path:
        joblib.dump(lr, model_path)
        print(f"Modelo guardado en: {model_path}")
    
    return lr, training_time


def train_random_forest(X_train, y_train, param_grid=None, model_path=None):
    """
    Entrena Random Forest con GridSearchCV.
    
    Args:
        X_train: Características de entrenamiento
        y_train: Target de entrenamiento
        param_grid (dict): Grilla de hiperparámetros
        model_path (str): Ruta para guardar el modelo
        
    Returns:
        tuple: (mejor_modelo, resultados_grid, tiempo_entrenamiento)
    """
    print("\n=== Entrenando Random Forest con GridSearchCV ===")
    
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [4, 6, 8],
            'min_samples_split': [2, 4],
            'min_samples_leaf': [1, 2]
        }
    
    print(f"Grilla de parámetros: {param_grid}")
    print(f"Total de combinaciones: {np.prod([len(v) for v in param_grid.values()])}")
    
    start_time = time.time()
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        rf, param_grid, 
        scoring='roc_auc', 
        cv=5, 
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    
    print(f"\nEntrenamiento completado en {training_time:.2f} segundos")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    print(f"Mejor CV AUC: {grid_search.best_score_:.4f}")
    
    if model_path:
        joblib.dump(grid_search.best_estimator_, model_path)
        print(f"Mejor modelo guardado en: {model_path}")
    
    return grid_search.best_estimator_, grid_search.cv_results_, training_time


def train_xgboost(X_train, y_train, param_grid=None, model_path=None):
    """
    Entrena XGBoost con GridSearchCV.
    
    Args:
        X_train: Características de entrenamiento
        y_train: Target de entrenamiento
        param_grid (dict): Grilla de hiperparámetros
        model_path (str): Ruta para guardar el modelo
        
    Returns:
        tuple: (mejor_modelo, resultados_grid, tiempo_entrenamiento)
    """
    if not XGBOOST_AVAILABLE:
        print("XGBoost no está disponible. Saltando entrenamiento.")
        return None, None, 0
    
    print("\n=== Entrenando XGBoost con GridSearchCV ===")
    
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.8, 1.0]
        }
    
    print(f"Grilla de parámetros: {param_grid}")
    print(f"Total de combinaciones: {np.prod([len(v) for v in param_grid.values()])}")
    
    start_time = time.time()
    
    xgb = XGBClassifier(
        use_label_encoder=False, 
        eval_metric='logloss', 
        random_state=42
    )
    
    grid_search = GridSearchCV(
        xgb, param_grid, 
        scoring='roc_auc', 
        cv=5, 
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    
    print(f"\nEntrenamiento completado en {training_time:.2f} segundos")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    print(f"Mejor CV AUC: {grid_search.best_score_:.4f}")
    
    if model_path:
        joblib.dump(grid_search.best_estimator_, model_path)
        print(f"Mejor modelo guardado en: {model_path}")
    
    return grid_search.best_estimator_, grid_search.cv_results_, training_time


def train_gradient_boosting(X_train, y_train, param_grid=None, model_path=None):
    """
    Entrena Gradient Boosting con GridSearchCV.
    
    Args:
        X_train: Características de entrenamiento
        y_train: Target de entrenamiento
        param_grid (dict): Grilla de hiperparámetros
        model_path (str): Ruta para guardar el modelo
        
    Returns:
        tuple: (mejor_modelo, resultados_grid, tiempo_entrenamiento)
    """
    print("\n=== Entrenando Gradient Boosting con GridSearchCV ===")
    
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.8, 1.0]
        }
    
    print(f"Grilla de parámetros: {param_grid}")
    
    start_time = time.time()
    
    gb = GradientBoostingClassifier(random_state=42)
    grid_search = GridSearchCV(
        gb, param_grid, 
        scoring='roc_auc', 
        cv=5, 
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    
    print(f"\nEntrenamiento completado en {training_time:.2f} segundos")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    print(f"Mejor CV AUC: {grid_search.best_score_:.4f}")
    
    if model_path:
        joblib.dump(grid_search.best_estimator_, model_path)
        print(f"Mejor modelo guardado en: {model_path}")
    
    return grid_search.best_estimator_, grid_search.cv_results_, training_time


def save_training_report(models_info, output_path="outputs/training_report.json"):
    """
    Guarda un reporte del entrenamiento.
    
    Args:
        models_info (dict): Información de los modelos entrenados
        output_path (str): Ruta del archivo de salida
    """
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'models': models_info
    }
    
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nReporte de entrenamiento guardado en: {output_path}")


if __name__ == "__main__":
    # Prueba del módulo
    print("=== Pipeline de entrenamiento ===\n")
    
    from data_preprocess import load_data, clean_data
    from features import create_features, preprocess_for_model
    
    # Cargar y preparar datos
    df = load_data("data/heart.csv")
    df = clean_data(df)
    df = create_features(df)
    X, y, scaler = preprocess_for_model(df, scaler_path="models/scaler.pkl", fit_scaler=True)
    
    # Dividir datos
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Aplicar SMOTE
    X_res, y_res = apply_smote(X_train, y_train)
    
    # Entrenar modelos
    models_info = {}
    
    # Baseline Logistic
    lr, lr_time = train_baseline_logistic(X_res, y_res, "models/lr_baseline.pkl")
    models_info['logistic_baseline'] = {
        'training_time': lr_time,
        'model_path': 'models/lr_baseline.pkl'
    }
    
    # Random Forest
    rf, rf_results, rf_time = train_random_forest(X_res, y_res, model_path="models/rf_best.pkl")
    models_info['random_forest'] = {
        'training_time': rf_time,
        'best_params': rf.get_params() if rf else None,
        'model_path': 'models/rf_best.pkl'
    }
    
    # XGBoost
    if XGBOOST_AVAILABLE:
        xgb, xgb_results, xgb_time = train_xgboost(X_res, y_res, model_path="models/xgb_best.pkl")
        models_info['xgboost'] = {
            'training_time': xgb_time,
            'best_params': xgb.get_params() if xgb else None,
            'model_path': 'models/xgb_best.pkl'
        }
    
    # Guardar reporte
    save_training_report(models_info)
    
    print("\n=== Entrenamiento completado ===")
