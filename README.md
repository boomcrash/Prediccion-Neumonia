# Detección de neumonía en radiografías de tórax

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

Red neuronal convolucional (CNN) que clasifica una radiografía de tórax como **NORMAL** o **NEUMONÍA**. El notebook cubre el flujo completo: carga de imágenes, preprocesamiento, balanceo de clases, entrenamiento, evaluación y predicción sobre imágenes propias.

> Proyecto educativo. No es un dispositivo médico y no debe usarse para diagnosticar.

| Radiografías normales | Radiografías con neumonía |
|---|---|
| ![Normales](docs/normales.png) | ![Neumonía](docs/neumonia.png) |

<p align="center">
  <img src="docs/prediccion.png" width="360" alt="Confianza de la predicción para una radiografía nueva"/><br/>
  <em>Predicción sobre una radiografía nueva: 96 % de confianza en neumonía.</em>
</p>

## Cómo funciona

1. **Datos:** radiografías organizadas en `chest_xray/train`, `test` y `val` (estructura del dataset público de radiografías de tórax). El dataset no está en el repositorio por su tamaño.
2. **Preprocesamiento:** redimensionado a 150×150, conversión a escala de grises y normalización.
3. **Balanceo:** técnicas de sobremuestreo y submuestreo de `imbalanced-learn`, verificadas con un gráfico de distribución de clases.
4. **Modelo:** CNN secuencial en Keras con tres bloques `Conv2D(64) + MaxPooling` y capas densas finales (cerca de 1 millón de parámetros). Optimizador Adam, 10 épocas y registro en TensorBoard.
5. **Predicción propia:** la función `preprocess_image` prepara una imagen nueva y el modelo devuelve la confianza para cada clase (ver `ejemplo_imagenes/`).

## Resultados

| Conjunto | Precisión |
|---|---|
| Entrenamiento | 99,4 % |
| Validación (18 imágenes) | 100 % |
| Prueba | 80,6 % |

La diferencia entre entrenamiento y prueba indica **sobreajuste**. Los conjuntos de validación y prueba del dataset original son pequeños y están desbalanceados, así que la precisión por sí sola no es una buena medida.

## Siguientes mejoras

- Aumento de datos (rotaciones, zoom) y regularización (`Dropout`, parada temprana).
- Métricas más informativas: sensibilidad, especificidad, matriz de confusión y curva ROC.
- Transfer learning con un modelo preentrenado.
- Interpretabilidad con Grad-CAM para ver en qué zona de la imagen se basa la predicción.

## Ejecutar

```bash
pip install tensorflow opencv-python scikit-image scikit-learn imbalanced-learn pandas matplotlib seaborn tqdm
jupyter notebook reconocimiento_neumonia_torax.ipynb
```

Descarga el dataset y colócalo en `chest_xray/`. Si existe `reconocimiento_neumonia.h5`, el notebook carga el modelo ya entrenado en lugar de reentrenar.
