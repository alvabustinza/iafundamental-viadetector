# Plan de trabajo — Clasificador de vías mineras

## Objetivo

Construir un prototipo académico que clasifique una vía minera completa como **seca** o **mojada** a partir de una foto aérea. La persona usuaria delimita manualmente la vía con un polígono y el modelo analiza toda la región trazada.

La etiqueta `mojada` se aplica cuando hay agua visible o el patrón alternado de franjas mojadas y secas característico del riego. La etiqueta `seca` se aplica cuando no se observan señales visuales de riego. Es una clasificación del estado visual de la vía, no una medición física de humedad.

Alcance de esta etapa:

- Trazado manual de la vía.
- Clasificación binaria: `seca` / `mojada`.
- Entrenamiento y demostración con un clasificador YOLO.

Fuera de alcance por ahora:

- Detección de cisternas.
- Segmentación automática de vías.
- Control o automatización del riego.

## Estado inicial verificado

- Actualmente, la carpeta contiene `clasificar_via.py` en la raíz.
- El anotador permite abrir fotos, trazar un polígono, previsualizar el recorte y guardar una etiqueta por foto.
- El recorte conserva el interior del polígono y se ajusta a 512 × 512 sin deformar la vía.
- La opción de clasificación admite pesos `.pt` de un modelo binario, pero faltan los pesos entrenados reales.
- Hay 105 archivos `.jpeg` identificados en el material original; 22 corresponden a `__MACOSX` y deben excluirse. Quedan 83 candidatos iniciales por revisar.
- El equipo cuenta con Python 3.13, Pillow, Tkinter y una NVIDIA RTX 4050 de 6 GB. PyTorch y Ultralytics aún deben instalarse en el entorno de entrenamiento.

## Estructura del proyecto

La estructura incluye las carpetas de trabajo y los archivos previstos para la entrega.

```text
iafundamentals_viadetector/
├── clasificar_via.py          # Anotador e interfaz de predicción actual
├── entrenar_via.py            # Punto de entrada reproducible de entrenamiento
├── requirements.txt           # Dependencias del proyecto
├── environment.yml            # Entorno base de Conda
├── README.md                  # Instrucciones breves de uso y resultados
├── data/
│   ├── original/
│   │   ├── imagenes/          # Fotos y fotogramas pendientes de etiquetar
│   │   ├── trabajadas/        # Fotos completas con un recorte ya etiquetado
│   │   └── videos/            # Videos fuente
│   ├── descartadas/           # Fotos ambiguas, repetidas o inutilizables
│   ├── registro_imagenes.csv  # Grupo, etiqueta, partición y observaciones
│   └── dataset_vias/
│       ├── train/
│       │   ├── seca/
│       │   └── mojada/
│       ├── val/
│       │   ├── seca/
│       │   └── mojada/
│       └── test/
│           ├── seca/
│           └── mojada/
├── modelos/
│   └── best.pt                # Pesos finales, si se obtiene un entrenamiento válido
├── resultados/
│   ├── metricas/              # Matrices de confusión y métricas exportadas
│   └── ejemplos/              # Predicciones usadas en la demostración
└── docs/
    ├── CONTEXTO_Y_PLAN.md      # Este plan
    └── ficha_resultados.md    # Datos, resultados, limitaciones y referencias
```

1. Copia las fotos en `data/original/imagenes/` y los videos en `data/original/videos/`.
2. Para etiquetar una toma de un video, guarda primero el fotograma como imagen en `data/original/imagenes/`.
3. Abre el anotador con `python .\clasificar_via.py` desde el entorno Conda activado. El botón **Abrir foto** se inicia en la carpeta de imágenes y los recortes se guardan en `data/dataset_vias/<partición>/<clase>/`.
4. Elige la partición y pulsa **Guardar seca** o **Guardar mojada**. Una vez guardado el recorte, el anotador mueve la foto completa de `imagenes/` a `trabajadas/`. Si vuelves a cargar una copia idéntica en `imagenes/`, el anotador la reconoce al abrirla y la mueve a `trabajadas/` usando el recorte existente.

## Plan de implementación

### 1. Preparar y validar el entorno

Desde la raíz del proyecto, crea y activa el entorno:

```powershell
conda env create -f environment.yml
conda activate viadetector
```

Si ya tienes el entorno creado, empieza con `conda activate viadetector`. Para usar la GPU, instala primero PyTorch con CUDA siguiendo el selector oficial. Después instala las librerías del proyecto y abre el anotador:

```powershell
python -m pip install -r requirements.txt
python .\clasificar_via.py
```

- [ ] Confirmar que abre una imagen, permite cerrar el polígono y guarda correctamente un recorte etiquetado.
- [ ] Comprobar `torch.cuda.is_available()`.
- [ ] Si CUDA no queda disponible, realizar una corrida breve en CPU solo para comprobar el flujo completo.

Referencia: [instalación oficial de PyTorch](https://pytorch.org/get-started/locally/).

### 2. Seleccionar las imágenes

- [ ] Excluir `__MACOSX` y archivos que no sean fotografías útiles.
- [ ] Revisar muestras de diferentes vuelos, sesiones o secuencias.
- [ ] Identificar ejemplos claros de ambas clases antes de etiquetar masivamente.
- [ ] Descartar o marcar como ambiguas las imágenes afectadas por sombras, reflejos, baja visibilidad o ausencia de vía clara.
- [ ] Priorizar variedad de tramos, iluminación y condiciones visuales; evitar que el conjunto quede compuesto por tomas casi idénticas.

### 3. Etiquetar y construir el dataset

- [ ] Delimitar solo la superficie transitable, incluyendo toda la franja relevante del patrón de riego.
- [ ] Guardar como `seca` o `mojada` según la definición del objetivo.
- [ ] Registrar cada imagen en `data/registro_imagenes.csv` con, como mínimo: nombre de archivo, grupo/vuelo, etiqueta, partición y observaciones.
- [ ] Mantener juntas las tomas casi idénticas de una misma secuencia: no deben repartirse entre entrenamiento y evaluación.
- [ ] Asignar imágenes a `train` y `val`, y reservar `test` para grupos independientes cuando haya suficientes.
- [ ] Asegurar que `val` y `test` contengan ambas clases cuando sea posible.

Formato esperado por Ultralytics: [datasets de clasificación](https://docs.ultralytics.com/datasets/classify/).

### 4. Entrenar y evaluar

- [ ] Crear `entrenar_via.py` para centralizar los parámetros y hacer repetible el entrenamiento.
- [ ] Usar inicialmente `yolo26n-cls.pt`, tamaño de imagen 224, semilla 42, lote 8 y `workers=0` en Windows.
- [ ] Ejecutar primero 2 épocas para comprobar la carga del dataset y la generación de pesos.
- [ ] Si la prueba inicial funciona, entrenar hasta 20 épocas con GPU y conservar `best.pt` en `modelos/`.
- [ ] Registrar cantidad de imágenes por clase, matriz de confusión, exactitud y sensibilidad por clase.
- [ ] Evaluar sobre `test` solo si este conjunto es realmente independiente; de lo contrario, declarar la corrida como demostración preliminar.
- [ ] Revisar errores relacionados con sombras, iluminación y franjas de riego poco visibles.

Referencia: [clasificación con Ultralytics](https://docs.ultralytics.com/tasks/classify/).

### 5. Preparar la demostración y entrega

- [ ] Abrir una foto nueva con el anotador.
- [ ] Trazar la vía y clasificarla usando `modelos/best.pt`.
- [ ] Mostrar al menos un caso seco y uno mojado, idealmente con franjas alternadas visibles en el segundo.
- [ ] Documentar en `docs/ficha_resultados.md`: datos usados, distribución por clase, separación por grupos, métricas, ejemplos de error y limitaciones.
- [ ] Incluir los pesos solo si el entrenamiento se completó y son reproducibles con el script entregado.
- [ ] Usar material autorizado y evitar publicar coordenadas o identificadores visibles.

## Criterios de aceptación

El prototipo estará listo para la entrega cuando:

1. El anotador pueda generar recortes de una vía delimitada manualmente.
2. Exista un conjunto de entrenamiento con ejemplos claros de ambas clases y una separación documentada por vuelo o secuencia.
3. `entrenar_via.py` pueda producir pesos y métricas reproducibles.
4. La interfaz pueda cargar `best.pt` y devolver una predicción binaria para una foto nueva.
5. La ficha de resultados explique con claridad el alcance y las limitaciones del prototipo.

## Prioridad si el plazo es de ocho horas

1. **0–30 min:** verificar el anotador, crear el entorno y comprobar GPU.
2. **30 min–3 h 30 min:** seleccionar y etiquetar ejemplos variados y claros de ambas clases.
3. **Resto del tiempo:** entrenamiento corto, revisión de errores, ajuste mínimo y preparación de la demostración.

La prioridad es obtener fotos representativas e independientes. Aumentar la cantidad de imágenes casi idénticas aporta poco a la validez de la evaluación.

## Referencias de antecedentes

- Cheng et al. (2019), clasificación visual del estado de carreteras.
- Du et al. (2024), clasificación visual del estado de carreteras.
