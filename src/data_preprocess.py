"""
Módulo de preprocesamiento de datos
Funciones para carga y limpieza del dataset de enfermedades cardíacas
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


def load_data(path="data/heart.csv"):
    """
    Carga el dataset desde la ruta especificada.
    
    Args:
        path (str): Ruta al archivo CSV
        
    Returns:
        pd.DataFrame: Dataset cargado
    """
    try:
        df = pd.read_csv(path)
        print(f"Dataset cargado exitosamente: {df.shape[0]} registros, {df.shape[1]} columnas")
        return df
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en {path}")
        raise
    except Exception as e:
        print(f"Error al cargar el dataset: {str(e)}")
        raise


def clean_data(df):
    """
    Limpia el dataset: maneja valores faltantes y convierte tipos de datos.
    
    Args:
        df (pd.DataFrame): Dataset a limpiar
        
    Returns:
        pd.DataFrame: Dataset limpio
    """
    # Crear copia para no modificar el original
    df = df.copy()
    
    # Reemplazar '?' por NaN si existe
    df = df.replace('?', np.nan)
    
    # Identificar columnas con valores faltantes
    missing_cols = df.columns[df.isnull().any()].tolist()
    
    if missing_cols:
        print(f"Columnas con valores faltantes: {missing_cols}")
        
        # Imputar ca y thal por moda (valores categóricos)
        categorical_cols = ['ca', 'thal']
        for col in categorical_cols:
            if col in df.columns and df[col].isnull().any():
                imputer = SimpleImputer(strategy='most_frequent')
                df[col] = imputer.fit_transform(df[[col]]).ravel()
                print(f"Columna '{col}' imputada con la moda")
        
        # Imputar columnas numéricas con la mediana si hay valores faltantes
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in missing_cols and col not in categorical_cols:
                imputer = SimpleImputer(strategy='median')
                df[col] = imputer.fit_transform(df[[col]]).ravel()
                print(f"Columna '{col}' imputada con la mediana")
    
    # Convertir todas las columnas a numérico cuando sea posible
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        except:
            pass
    
    # Verificar si quedan valores faltantes
    remaining_nulls = df.isnull().sum().sum()
    if remaining_nulls > 0:
        print(f"Advertencia: Quedan {remaining_nulls} valores faltantes después de la limpieza")
        # Eliminar filas con valores faltantes restantes
        df = df.dropna()
        print(f"Filas eliminadas. Nuevo tamaño: {df.shape[0]} registros")
    else:
        print("Limpieza completada: no hay valores faltantes")
    
    return df


def get_data_summary(df):
    """
    Genera un resumen estadístico del dataset.
    
    Args:
        df (pd.DataFrame): Dataset a resumir
        
    Returns:
        dict: Diccionario con estadísticas del dataset
    """
    summary = {
        'n_registros': df.shape[0],
        'n_columnas': df.shape[1],
        'columnas': df.columns.tolist(),
        'tipos_datos': df.dtypes.to_dict(),
        'valores_faltantes': df.isnull().sum().to_dict(),
        'estadisticas': df.describe().to_dict()
    }
    
    # Distribución de la variable objetivo si existe
    if 'target' in df.columns:
        summary['distribucion_target'] = df['target'].value_counts().to_dict()
        summary['proporcion_target'] = df['target'].value_counts(normalize=True).to_dict()
    
    return summary


if __name__ == "__main__":
    # Prueba del módulo
    print("=== Prueba del módulo de preprocesamiento ===\n")
    
    # Cargar datos
    df = load_data("data/heart.csv")
    
    print("\nInformación del dataset original:")
    print(df.info())
    
    print("\nPrimeras filas:")
    print(df.head())
    
    # Limpiar datos
    print("\n=== Limpiando datos ===")
    df_clean = clean_data(df)
    
    print("\nInformación del dataset limpio:")
    print(df_clean.info())
    
    # Guardar dataset limpio
    output_path = "data/heart_clean.csv"
    df_clean.to_csv(output_path, index=False)
    print(f"\nDataset limpio guardado en: {output_path}")
    
    # Resumen
    print("\n=== Resumen del dataset ===")
    summary = get_data_summary(df_clean)
    print(f"Registros: {summary['n_registros']}")
    print(f"Columnas: {summary['n_columnas']}")
    if 'distribucion_target' in summary:
        print(f"Distribución de target: {summary['distribucion_target']}")
