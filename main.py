"""
Script principal - Pipeline completo de predicción de enfermedades cardíacas
Ejecuta todos los pasos: preprocesamiento, entrenamiento y evaluación
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Añadir src al path
sys.path.insert(0, os.path.dirname(__file__))

from src.data_preprocess import load_data, clean_data, get_data_summary
from src.features import create_features, preprocess_for_model
from src.train import (
    split_data, apply_smote, train_baseline_logistic,
    train_random_forest, train_xgboost, train_gradient_boosting,
    save_training_report
)
from src.evaluate import (
    evaluate_model, plot_confusion_matrix, plot_roc_curve,
    plot_roc_comparison, plot_feature_importance,
    save_metrics_report, generate_classification_report
)
import joblib


def main():
    """
    Ejecuta el pipeline completo de machine learning.
    """
    print("=" * 80)
    print("PROYECTO: PREDICCIÓN DE ENFERMEDADES CARDÍACAS")
    print("Dataset: Cleveland Heart Disease (UCI)")
    print("=" * 80)
    
    # =========================================================================
    # PASO 1: CARGA Y PREPROCESAMIENTO DE DATOS
    # =========================================================================
    print("\n" + "=" * 80)
    print("PASO 1: CARGA Y PREPROCESAMIENTO DE DATOS")
    print("=" * 80)
    
    # Cargar datos
    df = load_data("data/heart.csv")
    
    # Limpiar datos
    df_clean = clean_data(df)
    
    # Guardar dataset limpio
    df_clean.to_csv("data/heart_clean.csv", index=False)
    
    # Resumen
    summary = get_data_summary(df_clean)
    print(f"\nResumen del dataset:")
    print(f"  Total de registros: {summary['n_registros']}")
    print(f"  Total de características: {summary['n_columnas']}")
    if 'distribucion_target' in summary:
        print(f"  Distribución de target: {summary['distribucion_target']}")
    
    # =========================================================================
    # PASO 2: INGENIERÍA DE CARACTERÍSTICAS
    # =========================================================================
    print("\n" + "=" * 80)
    print("PASO 2: INGENIERÍA DE CARACTERÍSTICAS")
    print("=" * 80)
    
    # Crear nuevas características
    df_featured = create_features(df_clean)
    
    # Preprocesar para modelado
    X, y, scaler = preprocess_for_model(
        df_featured, 
        scaler_path="models/scaler.pkl", 
        fit_scaler=True
    )
    
    print(f"\nDimensiones finales:")
    print(f"  X: {X.shape}")
    print(f"  y: {y.shape}")
    
    # =========================================================================
    # PASO 3: DIVISIÓN DE DATOS Y BALANCEO
    # =========================================================================
    print("\n" + "=" * 80)
    print("PASO 3: DIVISIÓN DE DATOS Y BALANCEO CON SMOTE")
    print("=" * 80)
    
    # Dividir datos
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    
    # Aplicar SMOTE solo al conjunto de entrenamiento
    X_res, y_res = apply_smote(X_train, y_train, random_state=42)
    
    # =========================================================================
    # PASO 4: ENTRENAMIENTO DE MODELOS
    # =========================================================================
    print("\n" + "=" * 80)
    print("PASO 4: ENTRENAMIENTO DE MODELOS")
    print("=" * 80)
    
    models_info = {}
    trained_models = {}
    
    # Modelo 1: Regresión Logística (Baseline)
    print("\n" + "-" * 80)
    lr, lr_time = train_baseline_logistic(
        X_res, y_res, 
        model_path="models/lr_baseline.pkl"
    )
    trained_models['Logistic Regression'] = lr
    models_info['logistic_baseline'] = {
        'training_time': lr_time,
        'model_path': 'models/lr_baseline.pkl'
    }
    
    # Modelo 2: Random Forest con GridSearchCV
    print("\n" + "-" * 80)
    rf, rf_results, rf_time = train_random_forest(
        X_res, y_res,
        param_grid={
            'n_estimators': [100, 200],
            'max_depth': [4, 6, 8],
            'min_samples_split': [2, 4],
            'min_samples_leaf': [1, 2]
        },
        model_path="models/rf_best.pkl"
    )
    trained_models['Random Forest'] = rf
    models_info['random_forest'] = {
        'training_time': rf_time,
        'best_params': rf.get_params(),
        'model_path': 'models/rf_best.pkl'
    }
    
    # Modelo 3: Gradient Boosting con GridSearchCV
    print("\n" + "-" * 80)
    gb, gb_results, gb_time = train_gradient_boosting(
        X_res, y_res,
        param_grid={
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.8, 1.0]
        },
        model_path="models/gb_best.pkl"
    )
    trained_models['Gradient Boosting'] = gb
    models_info['gradient_boosting'] = {
        'training_time': gb_time,
        'best_params': gb.get_params(),
        'model_path': 'models/gb_best.pkl'
    }
    
    # Modelo 4: XGBoost (si está disponible)
    print("\n" + "-" * 80)
    xgb, xgb_results, xgb_time = train_xgboost(
        X_res, y_res,
        param_grid={
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.01, 0.1]
        },
        model_path="models/xgb_best.pkl"
    )
    if xgb is not None:
        trained_models['XGBoost'] = xgb
        models_info['xgboost'] = {
            'training_time': xgb_time,
            'best_params': xgb.get_params(),
            'model_path': 'models/xgb_best.pkl'
        }
    
    # Guardar reporte de entrenamiento
    save_training_report(models_info, "outputs/training_report.json")
    
    # =========================================================================
    # PASO 5: EVALUACIÓN DE MODELOS
    # =========================================================================
    print("\n" + "=" * 80)
    print("PASO 5: EVALUACIÓN DE MODELOS EN CONJUNTO DE PRUEBA")
    print("=" * 80)
    
    all_metrics = {}
    
    for name, model in trained_models.items():
        print("\n" + "-" * 80)
        
        # Evaluar modelo
        metrics = evaluate_model(model, X_test, y_test, name)
        all_metrics[name] = metrics
        
        # Predicciones
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Generar gráficos individuales
        model_slug = name.replace(' ', '_').lower()
        
        plot_confusion_matrix(
            y_test, y_pred, name,
            output_path=f"outputs/figures/confusion_{model_slug}.png"
        )
        
        plot_roc_curve(
            y_test, y_proba, name,
            output_path=f"outputs/figures/roc_{model_slug}.png"
        )
        
        # Reporte de clasificación
        generate_classification_report(
            y_test, y_pred,
            output_path=f"outputs/classification_report_{model_slug}.txt"
        )
    
    # =========================================================================
    # PASO 6: GRÁFICOS COMPARATIVOS Y FEATURE IMPORTANCE
    # =========================================================================
    print("\n" + "=" * 80)
    print("PASO 6: GENERACIÓN DE GRÁFICOS COMPARATIVOS")
    print("=" * 80)
    
    # Comparación de curvas ROC
    plot_roc_comparison(
        trained_models, X_test, y_test,
        output_path="outputs/figures/roc_compare.png"
    )
    
    # Feature importance para modelos basados en árboles
    tree_models = ['Random Forest', 'Gradient Boosting', 'XGBoost']
    for name in tree_models:
        if name in trained_models:
            plot_feature_importance(
                trained_models[name],
                X.columns.tolist(),
                name,
                top_n=15,
                output_path=f"outputs/figures/feat_imp_{name.replace(' ', '_').lower()}.png"
            )
    
    # Guardar métricas finales
    save_metrics_report(all_metrics, "outputs/metrics_report.json")
    
    # =========================================================================
    # PASO 7: RESUMEN Y SELECCIÓN DEL MEJOR MODELO
    # =========================================================================
    print("\n" + "=" * 80)
    print("PASO 7: RESUMEN Y SELECCIÓN DEL MEJOR MODELO")
    print("=" * 80)
    
    # Encontrar el mejor modelo según AUC
    best_model_name = max(all_metrics.items(), key=lambda x: x[1]['roc_auc'])[0]
    best_metrics = all_metrics[best_model_name]
    
    print(f"\nMejor modelo: {best_model_name}")
    print(f"  ROC AUC:   {best_metrics['roc_auc']:.4f}")
    print(f"  Accuracy:  {best_metrics['accuracy']:.4f}")
    print(f"  Precision: {best_metrics['precision']:.4f}")
    print(f"  Recall:    {best_metrics['recall']:.4f}")
    print(f"  F1-Score:  {best_metrics['f1_score']:.4f}")
    
    # Copiar el mejor modelo como modelo final
    best_model = trained_models[best_model_name]
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\nMejor modelo guardado en: models/best_model.pkl")
    
    # Guardar metadata del mejor modelo
    with open("models/best_model_info.txt", "w") as f:
        f.write(f"Mejor Modelo: {best_model_name}\n")
        f.write(f"ROC AUC: {best_metrics['roc_auc']:.4f}\n")
        f.write(f"Accuracy: {best_metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {best_metrics['precision']:.4f}\n")
        f.write(f"Recall: {best_metrics['recall']:.4f}\n")
        f.write(f"F1-Score: {best_metrics['f1_score']:.4f}\n")
    
    # =========================================================================
    # FINALIZACIÓN
    # =========================================================================
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETADO EXITOSAMENTE")
    print("=" * 80)
    print("\nArchivos generados:")
    print("  - Modelos entrenados en: models/")
    print("  - Gráficos en: outputs/figures/")
    print("  - Métricas en: outputs/metrics_report.json")
    print("  - Reporte de entrenamiento en: outputs/training_report.json")
    print("\nPara ver la documentación completa, abrir:")
    print("  reports/documentacion_completa.html")
    print("=" * 80)


if __name__ == "__main__":
    main()
