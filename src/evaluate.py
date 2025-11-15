"""
Módulo de evaluación de modelos
Genera métricas, matrices de confusión, curvas ROC y otros gráficos
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix,
    classification_report, precision_recall_curve
)

# Configuración de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evalúa un modelo y retorna métricas completas.
    
    Args:
        model: Modelo entrenado
        X_test: Características de prueba
        y_test: Target de prueba
        model_name (str): Nombre del modelo
        
    Returns:
        dict: Diccionario con todas las métricas
    """
    print(f"\n=== Evaluando {model_name} ===")
    
    # Predicciones
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Métricas
    metrics = {
        'model_name': model_name,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1_score': float(f1_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_proba))
    }
    
    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    metrics['confusion_matrix'] = {
        'true_negative': int(cm[0, 0]),
        'false_positive': int(cm[0, 1]),
        'false_negative': int(cm[1, 0]),
        'true_positive': int(cm[1, 1])
    }
    
    # Imprimir resultados
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
    print(f"\nMatriz de Confusión:")
    print(f"  TN: {cm[0,0]:3d}  FP: {cm[0,1]:3d}")
    print(f"  FN: {cm[1,0]:3d}  TP: {cm[1,1]:3d}")
    
    return metrics


def plot_confusion_matrix(y_test, y_pred, model_name="Model", output_path=None):
    """
    Genera y guarda la matriz de confusión.
    
    Args:
        y_test: Target real
        y_pred: Predicciones
        model_name (str): Nombre del modelo
        output_path (str): Ruta para guardar la imagen
    """
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Sin enfermedad', 'Con enfermedad'],
                yticklabels=['Sin enfermedad', 'Con enfermedad'])
    plt.title(f'Matriz de Confusión - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('Valor Real', fontsize=12)
    plt.xlabel('Valor Predicho', fontsize=12)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Matriz de confusión guardada en: {output_path}")
    
    plt.close()


def plot_roc_curve(y_test, y_proba, model_name="Model", output_path=None):
    """
    Genera y guarda la curva ROC.
    
    Args:
        y_test: Target real
        y_proba: Probabilidades predichas
        model_name (str): Nombre del modelo
        output_path (str): Ruta para guardar la imagen
    """
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos (FPR)', fontsize=12)
    plt.ylabel('Tasa de Verdaderos Positivos (TPR)', fontsize=12)
    plt.title(f'Curva ROC - {model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Curva ROC guardada en: {output_path}")
    
    plt.close()


def plot_roc_comparison(models_dict, X_test, y_test, output_path=None):
    """
    Compara curvas ROC de múltiples modelos.
    
    Args:
        models_dict (dict): Diccionario {nombre: modelo}
        X_test: Características de prueba
        y_test: Target de prueba
        output_path (str): Ruta para guardar la imagen
    """
    plt.figure(figsize=(10, 7))
    
    colors = ['darkorange', 'green', 'red', 'purple', 'brown']
    
    for idx, (name, model) in enumerate(models_dict.items()):
        if model is None:
            continue
        
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, lw=2, color=colors[idx % len(colors)],
                 label=f'{name} (AUC = {roc_auc:.4f})')
    
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos (FPR)', fontsize=12)
    plt.ylabel('Tasa de Verdaderos Positivos (TPR)', fontsize=12)
    plt.title('Comparación de Curvas ROC', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Comparación de curvas ROC guardada en: {output_path}")
    
    plt.close()


def plot_feature_importance(model, feature_names, model_name="Model", 
                            top_n=15, output_path=None):
    """
    Grafica la importancia de características.
    
    Args:
        model: Modelo con feature_importances_
        feature_names (list): Nombres de las características
        model_name (str): Nombre del modelo
        top_n (int): Número de características top a mostrar
        output_path (str): Ruta para guardar la imagen
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"El modelo {model_name} no tiene feature_importances_")
        return
    
    importances = model.feature_importances_
    # Ajustar top_n si es mayor que el número de características
    top_n = min(top_n, len(importances))
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(top_n), importances[indices], align='center')
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Importancia', fontsize=12)
    plt.title(f'Top {top_n} Características Más Importantes - {model_name}', 
              fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Importancia de características guardada en: {output_path}")
    
    plt.close()


def plot_precision_recall_curve(y_test, y_proba, model_name="Model", output_path=None):
    """
    Genera curva Precision-Recall.
    
    Args:
        y_test: Target real
        y_proba: Probabilidades predichas
        model_name (str): Nombre del modelo
        output_path (str): Ruta para guardar la imagen
    """
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Curva Precision-Recall - {model_name}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Curva Precision-Recall guardada en: {output_path}")
    
    plt.close()


def evaluate_by_subgroup(model, X_test, y_test, subgroup_feature, 
                        subgroup_values, model_name="Model"):
    """
    Evalúa el modelo por subgrupos (e.g., sexo, edad).
    
    Args:
        model: Modelo entrenado
        X_test: Características de prueba
        y_test: Target de prueba
        subgroup_feature (str): Nombre de la característica de subgrupo
        subgroup_values (list): Valores del subgrupo a evaluar
        model_name (str): Nombre del modelo
        
    Returns:
        dict: Métricas por subgrupo
    """
    print(f"\n=== Evaluación por subgrupo: {subgroup_feature} ({model_name}) ===")
    
    subgroup_metrics = {}
    
    for value in subgroup_values:
        # Filtrar por subgrupo
        mask = X_test[subgroup_feature] == value
        X_sub = X_test[mask]
        y_sub = y_test[mask]
        
        if len(y_sub) == 0:
            print(f"No hay datos para {subgroup_feature}={value}")
            continue
        
        # Predicciones
        y_pred = model.predict(X_sub)
        
        # Métricas
        metrics = {
            'n_samples': int(len(y_sub)),
            'accuracy': float(accuracy_score(y_sub, y_pred)),
            'precision': float(precision_score(y_sub, y_pred, zero_division=0)),
            'recall': float(recall_score(y_sub, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y_sub, y_pred, zero_division=0))
        }
        
        subgroup_metrics[str(value)] = metrics
        
        print(f"\n{subgroup_feature}={value} (n={metrics['n_samples']}):")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    return subgroup_metrics


def save_metrics_report(metrics_dict, output_path="outputs/metrics_report.json"):
    """
    Guarda el reporte de métricas en formato JSON.
    
    Args:
        metrics_dict (dict): Diccionario con métricas de todos los modelos
        output_path (str): Ruta del archivo de salida
    """
    with open(output_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    
    print(f"\nReporte de métricas guardado en: {output_path}")


def generate_classification_report(y_test, y_pred, output_path=None):
    """
    Genera reporte de clasificación detallado.
    
    Args:
        y_test: Target real
        y_pred: Predicciones
        output_path (str): Ruta para guardar el reporte
        
    Returns:
        str: Reporte de clasificación
    """
    report = classification_report(y_test, y_pred, 
                                   target_names=['Sin enfermedad', 'Con enfermedad'])
    
    print("\n=== Reporte de Clasificación ===")
    print(report)
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)
        print(f"Reporte guardado en: {output_path}")
    
    return report


if __name__ == "__main__":
    # Prueba del módulo
    print("=== Pipeline de evaluación ===\n")
    
    from data_preprocess import load_data, clean_data
    from features import create_features, preprocess_for_model
    from train import split_data
    
    # Cargar y preparar datos
    df = load_data("data/heart.csv")
    df = clean_data(df)
    df = create_features(df)
    X, y, scaler = preprocess_for_model(df, scaler_path="models/scaler.pkl", fit_scaler=False)
    
    # Dividir datos
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Cargar modelos
    print("\n=== Cargando modelos ===")
    models = {
        'Logistic Regression': joblib.load("models/lr_baseline.pkl"),
        'Random Forest': joblib.load("models/rf_best.pkl")
    }
    
    try:
        models['XGBoost'] = joblib.load("models/xgb_best.pkl")
    except:
        print("XGBoost no disponible")
    
    # Evaluar modelos
    all_metrics = {}
    
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test, name)
        all_metrics[name] = metrics
        
        # Generar gráficos
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        plot_confusion_matrix(y_test, y_pred, name, 
                            f"outputs/figures/confusion_{name.replace(' ', '_').lower()}.png")
        plot_roc_curve(y_test, y_proba, name, 
                      f"outputs/figures/roc_{name.replace(' ', '_').lower()}.png")
    
    # Comparación de curvas ROC
    plot_roc_comparison(models, X_test, y_test, "outputs/figures/roc_compare.png")
    
    # Importancia de características para Random Forest
    if 'Random Forest' in models:
        plot_feature_importance(models['Random Forest'], X.columns.tolist(),
                              'Random Forest', output_path="outputs/figures/feat_imp_rf.png")
    
    # Guardar métricas
    save_metrics_report(all_metrics)
    
    print("\n=== Evaluación completada ===")
