"""Funciones que deben ser idénticas en todos los notebooks del proyecto.

Contiene: carga y validación de datos, limpieza de texto, deduplicación,
particiones, métricas y registro de resultados. Los modelos y su
entrenamiento viven en los notebooks.
"""
import html
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score)
from sklearn.model_selection import train_test_split

SEMILLA = 42
ARCHIVO_ZIP = "nlp-getting-started.zip"
ARCHIVOS_CSV = ("train.csv", "test.csv", "sample_submission.csv")
CARPETA_DATOS = Path("datos")
CARPETA_RESULTADOS = Path("resultados")


# ---------------------------------------------------------------- datos
def _tiene_csv(carpeta):
    return all((Path(carpeta) / nombre).is_file() for nombre in ARCHIVOS_CSV)


def _extraer(ruta_zip):
    """Extrae solo los tres CSV esperados."""
    CARPETA_DATOS.mkdir(exist_ok=True)
    with zipfile.ZipFile(ruta_zip) as archivo:
        faltan = set(ARCHIVOS_CSV) - set(archivo.namelist())
        if faltan:
            raise ValueError(f"El zip no contiene: {sorted(faltan)}")
        for nombre in ARCHIVOS_CSV:
            archivo.extract(nombre, CARPETA_DATOS)
    return CARPETA_DATOS


def _localizar_datos():
    """Busca los CSV o el zip; en Colab, si no están, pide subir el zip."""
    for carpeta in (CARPETA_DATOS, Path(".")):
        if _tiene_csv(carpeta):
            return carpeta
    for carpeta in (Path("."), CARPETA_DATOS, Path("..")):
        if (carpeta / ARCHIVO_ZIP).is_file():
            return _extraer(carpeta / ARCHIVO_ZIP)

    mensaje = (
        f"No se encontraron los datos. Descargue '{ARCHIVO_ZIP}' desde "
        "https://www.kaggle.com/competitions/nlp-getting-started/data "
        "y súbalo o cópielo en la carpeta de trabajo."
    )
    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError(mensaje)

    print(mensaje)
    for nombre in files.upload():
        if nombre.lower().endswith(".zip"):
            return _extraer(nombre)
    if _tiene_csv("."):
        return Path(".")
    raise FileNotFoundError(mensaje)


def validar_datos(train, test):
    assert list(train.columns) == ["id", "keyword", "location", "text", "target"]
    assert list(test.columns) == ["id", "keyword", "location", "text"]
    assert train.shape[0] == 7613, f"train.csv tiene {train.shape[0]} filas"
    assert test.shape[0] == 3263, f"test.csv tiene {test.shape[0]} filas"
    assert train["id"].is_unique and test["id"].is_unique
    assert train["text"].notna().all() and test["text"].notna().all()
    assert train["target"].value_counts().to_dict() == {0: 4342, 1: 3271}


def cargar_datos():
    """Devuelve (train, test) tal como vienen de Kaggle, ya validados."""
    carpeta = _localizar_datos()
    train = pd.read_csv(carpeta / "train.csv")
    test = pd.read_csv(carpeta / "test.csv")
    validar_datos(train, test)
    return train, test


# ---------------------------------------------------------------- texto
_TOKEN = re.compile(r"<(?:url|user|hashtag|number)>|[a-z]+(?:'[a-z]+)*|[!?.]")


def limpiar_texto(texto):
    """Limpieza ligera con marcadores al estilo de GloVe Twitter."""
    t = html.unescape(html.unescape(str(texto)))
    # Apóstrofo mal codificado frecuente en este dataset, y apóstrofo tipográfico.
    t = t.replace("\x89\xdb\xaa", "'").replace("’", "'")
    t = re.sub(r"[^\x00-\x7f]+", " ", t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " <url> ", t)
    t = re.sub(r"@\w+", " <user> ", t)
    t = re.sub(r"#(?=\w)", " <hashtag> ", t)
    t = re.sub(r"\d+(?:[.,:]\d+)*", " <number> ", t)
    t = re.sub(r"([a-z])\1{2,}", r"\1\1", t)
    # Nunca se devuelve vacío: una secuencia sin tokens rompe el enmascarado.
    return " ".join(_TOKEN.findall(t)) or "<empty>"


def agregar_columnas(df):
    """Añade 'texto' (limpio) y 'texto_kw' (keyword antepuesta)."""
    df = df.copy()
    df["texto"] = df["text"].map(limpiar_texto)
    keyword = df["keyword"].fillna("").map(lambda k: unquote(k).lower())
    df["texto_kw"] = np.where(keyword != "", keyword + " <sep> " + df["texto"], df["texto"])
    return df


def deduplicar(df, columna="texto"):
    """Deja una fila por texto con la etiqueta mayoritaria; los empates se eliminan."""
    media = df.groupby(columna)["target"].transform("mean")
    mayoritarias = df[(media != 0.5) & (df["target"] == (media > 0.5).astype(int))]
    return mayoritarias.drop_duplicates(columna).reset_index(drop=True)


def particionar(df, semilla=SEMILLA):
    """70 % entrenamiento, 15 % validación y 15 % prueba, estratificadas."""
    entrenamiento, resto = train_test_split(
        df, test_size=0.30, stratify=df["target"], random_state=semilla)
    validacion, prueba = train_test_split(
        resto, test_size=0.50, stratify=resto["target"], random_state=semilla)
    return tuple(p.reset_index(drop=True) for p in (entrenamiento, validacion, prueba))


def preparar_datos():
    """Devuelve (entrenamiento, validacion, prueba, test_kaggle)."""
    train, test = cargar_datos()
    unicos = deduplicar(agregar_columnas(train))
    entrenamiento, validacion, prueba = particionar(unicos)
    return entrenamiento, validacion, prueba, agregar_columnas(test)


# ---------------------------------------------------------------- evaluación
def calcular_metricas(y, prob, umbral=0.5):
    y, prob = np.asarray(y), np.asarray(prob)
    pred = (prob >= umbral).astype(int)
    _, fp, fn, _ = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "umbral": float(umbral),
        "f1_clase1": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "bce": float(log_loss(y, prob, labels=[0, 1])),
        "falsos_negativos": int(fn),
        "falsos_positivos": int(fp),
    }


_UMBRALES = np.round(np.arange(0.05, 0.96, 0.01), 2)


def umbral_max_f1(y, prob):
    """Umbral con mayor F1 de la clase 1. Elegir siempre sobre validación."""
    prob = np.asarray(prob)
    return float(max(_UMBRALES, key=lambda u: f1_score(y, prob >= u, zero_division=0)))


def umbral_emergencia(y, prob, precision_minima=0.70):
    """Umbral con mayor recall que mantiene la precisión mínima (None si no existe)."""
    prob = np.asarray(prob)
    for u in _UMBRALES:  # de menor a mayor: el primero válido tiene el mayor recall
        if precision_score(y, prob >= u, zero_division=0) >= precision_minima:
            return float(u)
    return None


def medir_latencia(predecir_uno, textos, n=200, calentamiento=10):
    """Latencia por tweet en ms. 'predecir_uno' recibe el texto original."""
    textos = list(textos)[: n + calentamiento]
    tiempos = []
    for texto in textos:
        inicio = time.perf_counter()
        predecir_uno(texto)
        tiempos.append((time.perf_counter() - inicio) * 1000)
    tiempos = tiempos[calentamiento:]
    return {"latencia_p50_ms": float(np.percentile(tiempos, 50)),
            "latencia_p95_ms": float(np.percentile(tiempos, 95))}


# ---------------------------------------------------------------- resultados
def guardar_resultados(modelo, metricas, predicciones):
    """Guarda métricas (JSON) y probabilidades por 'id' (CSV), sin el texto.

    predicciones: {nombre_particion: (ids, probabilidades)}
    """
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    ruta = CARPETA_RESULTADOS / f"{modelo}_metricas.json"
    ruta.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    tablas = [pd.DataFrame({"id": np.asarray(ids), "particion": nombre,
                            "probabilidad": np.asarray(prob)})
              for nombre, (ids, prob) in predicciones.items()]
    pd.concat(tablas).to_csv(CARPETA_RESULTADOS / f"{modelo}_predicciones.csv", index=False)


def crear_submission(ids, prob, umbral, modelo):
    """Crea el archivo para Kaggle y verifica su formato."""
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    envio = pd.DataFrame({"id": np.asarray(ids),
                          "target": (np.asarray(prob) >= umbral).astype(int)})
    assert list(envio.columns) == ["id", "target"]
    assert len(envio) == 3263 and set(envio["target"]) <= {0, 1}
    envio.to_csv(CARPETA_RESULTADOS / f"submission_{modelo}.csv", index=False)
    return envio
