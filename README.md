
# Clasificación Automatizada de Residuos Sólidos Urbanos mediante Redes Neuronales Convolucionales

**Proyecto Final — Visión Computacional**

**Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)**

Escuela Profesional de Ingeniería Informática y de Sistemas

**Docente:** Hans Harley Ccacyahuillca Bejar

## Integrantes

| Estudiante | Código |
|---|---|
| Brenda Lucía Mayhuire Chacón | 231445 |
| Yamir Wagner Florez Vega | 231442 |
| Adel Alejandro Merma Ccarhuarupay | 231446 |

## 1. Descripción del proyecto

Este proyecto presenta un estudio comparativo de cinco arquitecturas de redes neuronales convolucionales (CNN) para la clasificación automatizada de residuos sólidos urbanos mediante imágenes.

Se evalúa el aprendizaje desde cero frente al aprendizaje por transferencia (Transfer Learning), analizando tanto la calidad de clasificación como los costos computacionales.

El objetivo es identificar qué arquitectura ofrece el mejor equilibrio entre exactitud, capacidad de generalización, tiempo de entrenamiento, velocidad de inferencia y tamaño del modelo.

## 2. Objetivos

**Objetivo general**

Comparar el rendimiento de cinco modelos CNN para la clasificación automática de residuos sólidos urbanos en doce categorías.

**Objetivos específicos**

- Preparar y procesar un conjunto de 15,515 imágenes.
- Entrenar una CNN sencilla desde cero.
- Adaptar ResNet-18, VGG-16, MobileNetV3-Small y EfficientNet-B0 mediante aprendizaje por transferencia.
- Evaluar Accuracy, Precision, Recall y F1-score.
- Comparar el tiempo de entrenamiento, inferencia y almacenamiento.
- Identificar las principales dificultades de clasificación.

## 3. Conjunto de datos

Se utilizó un dataset de 15,515 imágenes RGB, distribuidas en doce categorías:

| N.º | Categoría | Descripción |
|---|---|---|
| 1 | battery | Baterías y pilas |
| 2 | biological | Residuos orgánicos |
| 3 | brown-glass | Vidrio marrón |
| 4 | cardboard | Cartón |
| 5 | clothes | Ropa y textiles |
| 6 | green-glass | Vidrio verde |
| 7 | metal | Objetos metálicos |
| 8 | paper | Papel |
| 9 | plastic | Plásticos |
| 10 | shoes | Calzado |
| 11 | trash | Residuos mixtos |
| 12 | white-glass | Vidrio transparente |

### División del dataset

| Conjunto | Porcentaje | Imágenes |
|---|---|---|
| Entrenamiento | 70 % | 10,860 |
| Validación | 15 % | 2,327 |
| Prueba | 15 % | 2,328 |
| **Total** | **100 %** | **15,515** |

Se aplicó una división estratificada para preservar aproximadamente la distribución de clases en cada conjunto.

## 4. Metodología

El desarrollo experimental se realizó mediante Google Colab, utilizando Python y PyTorch.

### Etapa 1. Preparación de datos

- Montaje de Google Drive.
- Extracción del dataset comprimido.
- Verificación de las doce categorías.
- Generación de conjuntos de entrenamiento, validación y prueba.
- Preprocesamiento y normalización de imágenes.

### Etapa 2. Implementación de modelos

Se evaluaron cinco arquitecturas:

**CNN sencilla:** modelo convolucional entrenado desde cero, utilizado como referencia.

**ResNet-18:** arquitectura residual preentrenada en ImageNet.

**VGG-16:** arquitectura convolucional profunda con bloques secuenciales.

**MobileNetV3-Small:** arquitectura ligera orientada a la eficiencia computacional.

**EfficientNet-B0:** arquitectura que busca equilibrar profundidad, ancho y resolución.

Los cuatro modelos preentrenados utilizaron extractores de características congelados y clasificadores adaptados a doce clases.

### Etapa 3. Entrenamiento

Configuración experimental:

- Plataforma: Google Colab.
- Framework: PyTorch y Torchvision.
- GPU: NVIDIA Tesla T4.
- Épocas: 3.
- Tamaño de lote: 16.
- Optimizador: Adam.
- Función de pérdida: Cross-Entropy Loss.
- Selección del modelo: mejor exactitud de validación.

### Etapa 4. Evaluación

Se utilizaron las siguientes métricas:

- **Accuracy:** proporción de predicciones correctas.
- **Precision macro:** precisión promedio entre categorías.
- **Recall macro:** capacidad promedio de recuperar ejemplos de cada categoría.
- **F1-score macro:** promedio del equilibrio entre Precision y Recall por categoría.
- **Tiempo de entrenamiento:** duración del entrenamiento.
- **Tiempo de inferencia:** duración de las predicciones sobre el conjunto de prueba.
- **Tamaño del modelo:** espacio de almacenamiento de los pesos.

## 5. Resultados experimentales

Los resultados se obtuvieron sobre el conjunto independiente de prueba de 2,328 imágenes.

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| **EfficientNet-B0** | **96.09 %** | **95.01 %** | **94.99 %** | **94.98 %** |
| MobileNetV3-Small | 94.24 % | 92.63 % | 92.30 % | 92.41 % |
| ResNet-18 | 93.60 % | 91.13 % | 91.30 % | 90.99 % |
| VGG-16 | 93.08 % | 90.89 % | 90.76 % | 90.71 % |
| CNN sencilla | 66.58 % | 63.30 % | 57.01 % | 58.77 % |

### Comparación de métricas

![Comparación de cinco modelos CNN](fig_1_metricas.png)

### Evolución del entrenamiento

![Curvas de entrenamiento y validación](fig_2_convergencia.png)

### F1-score por categoría

![F1-score por categoría](fig_3_f1_clase.png)

## 6. Evaluación de eficiencia computacional

| Modelo | Entrenamiento (s) | Inferencia (s) | Tamaño (MB) |
|---|---:|---:|---:|
| EfficientNet-B0 | 236.72 | 13.92 | 15.64 |
| MobileNetV3-Small | 233.15 | 13.76 | 5.97 |
| ResNet-18 | 235.67 | 13.78 | 44.80 |
| VGG-16 | 271.67 | 16.01 | 537.20 |
| CNN sencilla | 239.27 | 13.42 | 0.383 |

Nota: los tamaños de los tres modelos originales corresponden a los valores documentados en la segunda entrega.

![Eficiencia computacional](fig_4_eficiencia.png)

## 7. Matrices de confusión

Las siguientes matrices documentan el comportamiento de las tres arquitecturas utilizadas en la segunda entrega.

### CNN sencilla

![Matriz de confusión CNN sencilla](matriz_original_1.png)

### ResNet-18

![Matriz de confusión ResNet-18](matriz_original_2.png)

### VGG-16

![Matriz de confusión VGG-16](matriz_original_3.png)

Para MobileNetV3-Small y EfficientNet-B0 se incluyen resultados por categoría en el artículo y las salidas del notebook.

## 8. Análisis de resultados

EfficientNet-B0 obtuvo el mejor rendimiento global, alcanzando una exactitud del 96.09 % y un F1-score macro del 94.98 %.

MobileNetV3-Small alcanzó una exactitud del 94.24 % y destacó por su tamaño de aproximadamente 5.97 MB.

ResNet-18 y VGG-16 obtuvieron resultados competitivos, aunque fueron superados por ambas arquitecturas nuevas.

La CNN sencilla presentó un rendimiento considerablemente inferior, mostrando la ventaja del aprendizaje por transferencia bajo el protocolo experimental utilizado.

## 9. Conclusiones

1. El aprendizaje por transferencia permitió mejorar significativamente el rendimiento respecto a la CNN entrenada desde cero en tres épocas.

2. EfficientNet-B0 fue el mejor modelo en Accuracy y F1-score macro.

3. MobileNetV3-Small presentó una alternativa de menor tamaño con un rendimiento competitivo.

4. Las categorías visualmente similares, especialmente ciertos plásticos y vidrios, continúan representando dificultades para la clasificación.

5. La evaluación conjunta de métricas predictivas y eficiencia computacional permite seleccionar modelos de acuerdo con los requisitos de una aplicación.

## 10. Tecnologías utilizadas

- Python
- Google Colab
- PyTorch
- Torchvision
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- NVIDIA Tesla T4

## 11. Archivos del repositorio

- `Copia_de_06_Comparacion_Modelos_CNN_ipynb.ipynb`: notebook con implementación y resultados.
- `Articulo_Final_5_Modelos.tex`: código LaTeX del artículo.
- `Articulo_Final_5_Modelos (1).pdf`: informe científico final.
- `fig_1_metricas.png`: comparación de métricas.
- `fig_2_convergencia.png`: evolución de entrenamiento.
- `fig_3_f1_clase.png`: desempeño por categoría.
- `fig_4_eficiencia.png`: análisis de eficiencia.
- `matriz_original_1.png`, `matriz_original_2.png` y `matriz_original_3.png`: matrices de confusión.

## 12. Cómo reproducir el proyecto

1. Descargar o clonar el repositorio.
2. Abrir el archivo `.ipynb` en Google Colab.
3. Activar la aceleración por GPU.
4. Descargar el dataset y cargarlo en Google Drive.
5. Modificar la ruta del archivo ZIP según la ubicación del dataset.
6. Ejecutar las celdas de preprocesamiento y división de datos.
7. Ejecutar las celdas de entrenamiento o cargar los pesos disponibles.
8. Ejecutar las evaluaciones y generar las tablas y gráficas.

**Nota:** el dataset completo y los pesos de los modelos no se incluyen directamente en GitHub.

## 13. Documentación científica

El artículo presenta el marco teórico, metodología experimental, análisis estadístico, resultados, discusión y conclusiones de la investigación.

---

**Universidad Nacional de San Antonio Abad del Cusco — 2026**

**Curso:** Visión Computacional

**Docente:** Hans Harley Ccacyahuillca Bejar
