# SWAN-ML Surrogate Model

Este repositorio contiene el código y los datos mínimos necesarios para entrenar y validar modelos de *Machine Learning* orientados a reproducir el comportamiento del modelo numérico de oleaje espectral **SWAN**.

Incluye:
- Scripts principales para entrenar un MLP (`main_train_mlp_v2.py`)
- Script para realizar una Randomized Search CV (`randomnized_search_cv_pipeline.py`)
- Subconjuntos del dataset (`x_mlp_1980_*.pkl`, `y_mlp_1980_*.pkl`)
- Archivo `requirements.txt` con todas las dependencias

## 1. Crear y activar el entorno virtual

Para asegurar que todo funcione correctamente, crea un entorno virtual basado en `requirements.txt`.

### Crear el entorno virtual

**Windows:**
```
python -m venv .venv
```

**Linux/MacOS:**
```
python3 -m venv .venv
```

### Activar el entorno

**Windows (PowerShell):**
```
.\.venv\Scripts\Activate
```

**Linux/MacOS:**
```
source .venv/bin/activate
```

### Instalar dependencias
```
pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Ejecutar el modelo MLP

```
python main_train_mlp_v2.py
```

Este script:
- carga los datos `x_mlp_*.pkl` y `y_mlp_*.pkl`
- normaliza las entradas
- entrena el modelo MLP
- guarda predicciones y métricas

## 3. Ejecutar Randomized Search CV

```
python randomnized_search_cv_pipeline.py
```

Este script prueba distintas arquitecturas e hiperparámetros mediante validación cruzada.

## 4. Datos incluidos

Solo se incluyen los subconjuntos necesarios del dataset:

- `x_mlp_1980_*.pkl` → Entradas (instancias × 85 variables)
- `y_mlp_1980_*.pkl` → Salidas (instancias × 6195 nodos)

