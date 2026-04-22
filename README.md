# Modelo de prediccion con interfaz

Aplicacion en Python con una interfaz grafica usando `tkinter`, `numpy` y `scikit-learn` para entrenar un modelo de regresion lineal y realizar predicciones.

## Que hace

- Carga automaticamente `USA Housing Dataset.csv` desde el codigo (si existe junto a `modelo.py`).
- Incluye boton para volver a cargar ese dataset por defecto.
- Permite importar un archivo CSV propio.
- Entrena un modelo de regresion lineal multiple con `LinearRegression`.
- Predice el precio estimado a partir de 4 variables.

## Formato del CSV

El archivo debe incluir estas columnas:

- `area`
- `habitaciones`
- `edad`
- `distancia`
- `precio`

Tambien se soporta automaticamente el archivo `USA Housing Dataset.csv` con columnas como:

- `date`
- `price`
- `bedrooms`
- `bathrooms`
- `sqft_living`
- `yr_built`

Mapeo usado internamente para entrenar:

- `area` <- `sqft_living`
- `habitaciones` <- `bedrooms`
- `edad` <- `date - yr_built`
- `distancia` <- `bathrooms`
- `precio` <- `price`

## Ejecutar la interfaz

Instala dependencias una vez:

```powershell
c:/Users/57316/Downloads/modelo_prediccion/.venv/Scripts/python.exe -m pip install -r c:/Users/57316/Downloads/modelo_prediccion/requirements.txt
```

Luego ejecuta:

```powershell
c:/Users/57316/Downloads/modelo_prediccion/.venv/Scripts/python.exe c:/Users/57316/Downloads/modelo_prediccion/modelo.py
```

## Validacion rapida

```powershell
c:/Users/57316/Downloads/modelo_prediccion/.venv/Scripts/python.exe c:/Users/57316/Downloads/modelo_prediccion/modelo.py --self-test
```

