# Reconocimiento de caracteres manuscritos con redes siamesas

**Alberto Gutiérrez Escalona · Aprendizaje Automático y Profundo**

El objetivo es reconocer un carácter de un alfabeto que la red no ha visto durante el entrenamiento. Para cada consulta hay cinco opciones y un solo ejemplo de cada carácter. La red transforma cada imagen en un vector de 64 valores y elige la referencia más cercana a la consulta.

## Presentación

Descarga [Omniglot.html](Omniglot.html) y ábrelo en el navegador. El archivo incluye los pesos de las dos redes y funciona sin conexión.

En la diapositiva 12 puedes elegir un ejemplo, cambiar de modelo y pulsar **Ejecutar**. El navegador calcula la distancia entre la consulta y cada una de las cinco referencias. Las flechas permiten cambiar de diapositiva, **I** abre el índice y **F** activa la pantalla completa.

## Resultados

La red base acertó en 787 de las 1.000 consultas, 399 aciertos más que la comparación directa de píxeles. La variante con aumento de datos obtuvo el mejor F1 al verificar parejas.

| Método | Aciertos entre cinco opciones | Exactitud | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Píxeles | 388/1.000 | 38,8 % | 0,5171 | 0,8533 | 0,6440 |
| Siamesa base | 787/1.000 | 78,7 % | 0,7777 | 0,9123 | 0,8396 |
| Siamesa con aumento | 772/1.000 | 77,2 % | 0,7952 | 0,8950 | 0,8422 |

La tabla recoge dos pruebas distintas.

- **Reconocimiento entre cinco opciones.** Cada uno de los 20 alfabetos de prueba aporta 50 consultas. Siempre hay una referencia correcta y se elige la de menor distancia euclídea. Una elección al azar tendría un 20 % de acierto en promedio.
- **Verificación de parejas.** De las 8.000 parejas, 4.000 corresponden al mismo carácter y 4.000 a caracteres distintos. Para cada método se elige el umbral que maximiza el F1 en validación. Si la distancia entre dos imágenes no supera ese umbral, el modelo las considera del mismo carácter. La precisión, el *recall* y el F1 de la tabla corresponden a esta prueba.

La demostración usa por defecto la red con aumento porque acertó 211 de las 250 consultas de validación, frente a las 210 de la red base. En el conjunto de prueba, la red base consiguió 15 aciertos más. Para saber si esa diferencia se mantiene habría que repetir el entrenamiento con otras semillas.

## Datos

Omniglot contiene 32.460 imágenes de 1.623 caracteres. Cada carácter tiene 20 muestras. La división se hace por alfabetos completos para que los de prueba queden fuera del entrenamiento y la validación.

| Partición | Alfabetos | Caracteres | Imágenes utilizadas |
|---|---:|---:|---:|
| Entrenamiento | 25 | 826 | 16.519 |
| Validación | 5 | 138 | 2.760 |
| Prueba | 20 | 659 | 13.180 |

[dataset.py](dataset.py) invierte los niveles de gris, reduce cada imagen de 105 × 105 a 28 × 28 píxeles mediante interpolación bilineal y normaliza las intensidades al intervalo [0, 1]. Se excluye un duplicado de braille del conjunto de entrenamiento para evitar comparar una imagen consigo misma.

## Modelo y entrenamiento

[modelo.py](modelo.py) adapta una CNN de clasificación de dígitos a la comparación de caracteres. Las dos ramas comparten los 112.376 parámetros. Cada bloque aplica una convolución de 5 × 5, ReLU y *max pooling* de 2 × 2.

| Etapa | Salida por imagen |
|---|---|
| Entrada en escala de grises | 1 × 28 × 28 |
| Primer bloque convolucional | 6 × 14 × 14 |
| Segundo bloque convolucional | 16 × 7 × 7 |
| Aplanado | 784 valores |
| Capas densas | 120, 84 y 64 unidades |
| Normalización L2 | Vector de 64 componentes y norma 1 |

La pérdida contrastiva depende de la distancia euclídea D entre los dos vectores. Para dos escrituras del mismo carácter, la pérdida es D². Para caracteres distintos del mismo alfabeto, es max(0, 1 − D)².

Las dos redes parten de los mismos pesos y reciben las mismas parejas en el mismo orden. Cada lote contiene 32 parejas del mismo carácter y 32 de caracteres distintos. La segunda red aplica a cada imagen de entrenamiento una rotación de hasta ±10°, un desplazamiento de hasta el 10 % por eje y un factor de escala entre 0,9 y 1,1.

[configuracion.py](configuracion.py) fija la semilla en 42 y la tasa de aprendizaje de Adam en 0,001. Cada época tiene 100 lotes. El entrenamiento termina al alcanzar 20 épocas o tras cuatro épocas sin mejorar en las 2.000 parejas de validación. Los mejores pesos corresponden a la época 15 de la red base y a la 16 de la red con aumento.

## Ejecución en Ubuntu o WSL

El experimento se ejecutó en CPU con Python 3.12.3 y PyTorch 2.10.0. Desde la raíz del repositorio, crea el entorno e instala las dependencias de [requirements.txt](requirements.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Ejecuta los cuatro programas en orden. El primero descarga Omniglot si los datos aún no están en el equipo.

```bash
python 01_explorar_dataset.py
python 02_entrenar_modelo.py
python 03_evaluar_modelo.py
python 04_demostracion.py
python -m unittest -v
```

| Programa | Archivos que genera |
|---|---|
| [01_explorar_dataset.py](01_explorar_dataset.py) | Imágenes y particiones en `datos/`, inventario en `resultados/particiones.csv` |
| [02_entrenar_modelo.py](02_entrenar_modelo.py) | Pesos en `modelos/` y curvas de aprendizaje en `resultados/historial.csv` |
| [03_evaluar_modelo.py](03_evaluar_modelo.py) | Umbrales en `resultados/validacion.json` y métricas en `resultados/metricas.csv` |
| [04_demostracion.py](04_demostracion.py) | Gráficas en `resultados/graficas/` y ejemplos en `resultados/predicciones/` |

Las cinco pruebas de [test_proyecto.py](test_proyecto.py) comprueban las dimensiones y los pesos de la red, la pérdida, las particiones, los lotes y las métricas. Los datos, pesos y resultados se generan en local. El HTML conserva los valores de la ejecución original.

## Referencias

- Lake, Salakhutdinov y Tenenbaum (2015). [Omniglot, datos y particiones oficiales](https://github.com/brendenlake/omniglot).
- Koch, Zemel y Salakhutdinov (2015). [Siamese Neural Networks for One-shot Image Recognition](https://www.cs.toronto.edu/~zemel/documents/oneshot1.pdf). El artículo evalúa 20 opciones por consulta. En este experimento hay cinco, por lo que las tasas de acierto no son directamente comparables.
