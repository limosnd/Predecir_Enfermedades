# Predicción de Enfermedades Cardíacas

Proyecto de Machine Learning para predecir la presencia de enfermedades cardíacas utilizando el dataset Cleveland del UCI Machine Learning Repository.

## Pregunta de Investigación

**¿Es posible predecir la presencia de enfermedad cardíaca en un paciente utilizando variables clínicas del dataset Cleveland mediante modelos de machine learning?**

## Estructura del Proyecto

```
Predecir_Enfermedades/
├── data/
│   ├── heart.csv                    # Dataset original
│   ├── heart_clean.csv              # Dataset limpio
│   └── heart_processed.csv          # Dataset procesado
├── src/
│   ├── __init__.py
│   ├── data_preprocess.py           # Preprocesamiento de datos
│   ├── features.py                  # Ingeniería de características
│   ├── train.py                     # Entrenamiento de modelos
│   └── evaluate.py                  # Evaluación y métricas
├── models/
│   ├── scaler.pkl                   # StandardScaler ajustado
│   ├── lr_baseline.pkl              # Regresión Logística
│   ├── rf_best.pkl                  # Random Forest optimizado
│   ├── gb_best.pkl                  # Gradient Boosting optimizado
│   ├── xgb_best.pkl                 # XGBoost optimizado (opcional)
│   └── best_model.pkl               # Mejor modelo seleccionado
├── outputs/
│   ├── figures/                     # Gráficos generados
│   ├── metrics_report.json          # Métricas de todos los modelos
│   └── training_report.json         # Reporte de entrenamiento
├── notebooks/
│   └── eda.ipynb                    # Análisis Exploratorio de Datos
├── reports/
│   └── documentacion_completa.html  # Documentación completa
├── main.py                          # Script principal
└── requirements.txt                 # Dependencias
```

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/limosnd/Predecir_Enfermedades.git
cd Predecir_Enfermedades
```

### 2. Crear entorno virtual (recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

## Uso

### Ejecutar el pipeline completo

```bash
python main.py
```

Este comando ejecutará:
1. Carga y limpieza de datos
2. Ingeniería de características
3. División de datos y aplicación de SMOTE
4. Entrenamiento de múltiples modelos con GridSearchCV
5. Evaluación y generación de gráficos
6. Selección del mejor modelo

### Ejecutar módulos individuales

```bash
# Solo preprocesamiento
python src/data_preprocess.py

# Solo ingeniería de características
python src/features.py

# Solo entrenamiento
python src/train.py

# Solo evaluación
python src/evaluate.py
```

### Ejecutar el notebook de EDA

```bash
jupyter notebook notebooks/eda.ipynb
```

## Resultados

Los resultados se guardan en:
- **models/**: Modelos entrenados (.pkl)
- **outputs/figures/**: Gráficos (matrices de confusión, curvas ROC, etc.)
- **outputs/*.json**: Métricas en formato JSON

## Pipeline de ML

### 1. Preprocesamiento
- Carga de datos desde `data/heart.csv`
- Manejo de valores faltantes (imputación por moda/mediana)
- Conversión de tipos de datos

### 2. Ingeniería de Características
- **age_group**: Categorización de edad (<40, 40-55, >55)
- **risk_score**: Score de riesgo ponderado basado en variables clínicas
- **age_bp_interaction**: Interacción entre edad y presión arterial
- One-hot encoding de variables categóricas
- Escalado con StandardScaler

### 3. Entrenamiento
- División 80/20 (entrenamiento/prueba) con estratificación
- Aplicación de SMOTE en conjunto de entrenamiento
- Modelos entrenados:
  - Regresión Logística (baseline)
  - Random Forest con GridSearchCV
  - Gradient Boosting con GridSearchCV
  - XGBoost con GridSearchCV (opcional)
- Validación cruzada 5-fold
- Métrica objetivo: ROC AUC

### 4. Evaluación
- Métricas: Accuracy, Precision, Recall, F1-Score, ROC AUC
- Matrices de confusión
- Curvas ROC
- Feature importance
- Análisis PCA

## Tecnologías Utilizadas

- **Python 3.9+**
- **pandas**: Manipulación de datos
- **numpy**: Operaciones numéricas
- **scikit-learn**: Modelos de ML, preprocesamiento, métricas
- **imbalanced-learn**: SMOTE para balanceo de clases
- **xgboost**: Gradient boosting optimizado
- **matplotlib/seaborn**: Visualizaciones
- **joblib**: Serialización de modelos

## Dataset

**Cleveland Heart Disease Dataset** del UCI Machine Learning Repository.

- **Registros**: 303 pacientes
- **Características**: 14 variables clínicas
- **Target**: Presencia (1) o ausencia (0) de enfermedad cardíaca

### Variables

| Variable | Descripción | Tipo |
|----------|-------------|------|
| age | Edad en años | Numérica |
| sex | Sexo (1=masculino, 0=femenino) | Categórica |
| cp | Tipo de dolor de pecho (0-3) | Categórica |
| trestbps | Presión arterial en reposo (mm Hg) | Numérica |
| chol | Colesterol sérico (mg/dl) | Numérica |
| fbs | Glucemia en ayunas > 120 mg/dl (1=verdadero) | Categórica |
| restecg | Resultados electrocardiográficos en reposo (0-2) | Categórica |
| thalach | Frecuencia cardíaca máxima alcanzada | Numérica |
| exang | Angina inducida por ejercicio (1=sí) | Categórica |
| oldpeak | Depresión del ST inducida por ejercicio | Numérica |
| slope | Pendiente del segmento ST de ejercicio máximo (0-2) | Categórica |
| ca | Número de vasos principales coloreados (0-3) | Categórica |
| thal | Thalassemia (1=normal, 2=defecto fijo, 3=defecto reversible) | Categórica |
| target | Enfermedad cardíaca (1=presente, 0=ausente) | Binaria |

## Documentación Completa

Para ver la documentación detallada con todas las secciones (8-13), abrir:

```
reports/documentacion_completa.html
```

## Autor

Laura Isabel Montero

## Licencia

Este proyecto es de código abierto para fines educativos.

## Referencias

- Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. Irvine, CA: University of California, School of Information and Computer Science.
- Cleveland Heart Disease Dataset: https://archive.ics.uci.edu/ml/datasets/Heart+Disease
