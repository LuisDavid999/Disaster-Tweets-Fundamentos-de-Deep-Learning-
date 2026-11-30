# Disaster-Tweets-Fundamentos-de-Deep-Learning-

Clasificación de tweets para distinguir reportes de desastres reales de usos metafóricos o irrelevantes, mediante modelos de secuencia (LSTM / GRU).

Proyecto del curso Fundamentos de Deep Learning, Universidad de Antioquia.
Autor: Luis David Martínez Galindo.

> **Estado:** en implementación. Las secciones marcadas como *Pendiente* aún no están hechas.

## Video

*Pendiente: enlace al video de presentación en YouTube.*

## Documentos

- [ENTREGA1.PDF](ENTREGA1.PDF): informe de la primera entrega.
- `INFORME_PROYECTO.PDF`: informe final. *Pendiente.*

## Notebooks

Cada notebook debe ejecutarse por separado en Google Colab con «Entorno de ejecución → Ejecutar todas».

| Notebook | Contenido | Estado |
|---|---|---|
| `01 - exploración de datos.ipynb` | Exploración y calidad de los datos | Verificado en Colab |
| `02 - preprocesado.ipynb` | Limpieza, particiones y vectorización | Verificado en Colab |
| `03 - arquitectura de linea de base.ipynb` | TF-IDF con modelos lineales | Verificado en Colab |
| `04 - modelos de secuencia.ipynb` | BiGRU y BiLSTM | Verificado en Colab |
| `05 - embeddings glove.ipynb` | Modelos recurrentes con GloVe | Verificado en Colab |
| `06 - distilbert.ipynb` | Comparación con un Transformer (requiere GPU) | Verificado en Colab |
| `07 - comparacion de resultados.ipynb` | Métricas, errores y latencia | Falta repetirlo en Colab con los cuatro modelos |

## Datos

Competencia de Kaggle [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started).

| Archivo | Registros | Etiquetas |
|---|---|---|
| `train.csv` | 7 613 | Sí |
| `test.csv` | 3 263 | No |

Los datos no se incluyen en el repositorio. Para ejecutar los notebooks:

1. Inicie sesión en Kaggle y acepte las reglas de la competencia.
2. Descargue `nlp-getting-started.zip` desde la pestaña [Data](https://www.kaggle.com/competitions/nlp-getting-started/data).
3. En Colab, ejecute el notebook y suba el zip cuando aparezca el botón. En local, copie el zip en la carpeta del repositorio.

El notebook 05 descarga además los vectores [GloVe Twitter](https://nlp.stanford.edu/projects/glove/) de 100 dimensiones (unos 406 MB, sin cuenta) desde [gensim-data](https://github.com/RaRe-Technologies/gensim-data).

El notebook 06 descarga con [KerasHub](https://keras.io/keras_hub/) el modelo público `distil_bert_base_en_uncased` y, desde Hugging Face, el tokenizador de [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased).

## Resultados

| Modelo | F1 clase 1 | F1 macro | Recall clase 1 | Accuracy | Latencia p95 (ms) | Kaggle |
|---|---|---|---|---|---|---|
| TF-IDF + regresión logística (línea de base) | 0.737 | 0.780 | 0.726 | 0.789 | 3.5 | — |
| BiGRU con `keyword` (embeddings desde cero) | 0.726 | 0.758 | 0.776 | 0.762 | 8.3 | — |
| BiGRU + GloVe con ajuste fino | 0.753 | 0.790 | 0.759 | 0.797 | 8.5 | — |
| DistilBERT sin URL | 0.756 | 0.799 | 0.728 | 0.809 | 9.3 (GPU) | — |

Métricas sobre la partición de prueba interna, con el umbral elegido en validación. Latencia medida en CPU en un equipo local, salvo la de DistilBERT, medida en GPU en Colab. Las diferencias de F1 frente a la línea de base no son concluyentes (ver el notebook 07).

## Limitaciones

*Pendiente: sesgos del dataset, errores frecuentes y condiciones de uso. El modelo es un ejercicio académico y no debe usarse como único filtro en emergencias reales.*

## Referencias

*Pendiente: fuentes de datos, embeddings y modelos preentrenados utilizados.*
