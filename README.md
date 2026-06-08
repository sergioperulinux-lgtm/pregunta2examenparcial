# Alzheimer Classifier — Backend Flask

API REST para clasificar imágenes MRI con CNN entrenada en Kaggle.

## Archivos requeridos (colocar aquí antes de subir a GitHub)
- `alzheimer_model.keras` ← lo descargas de Google Colab
- `clases.json`           ← lo descargas de Google Colab

## Correr localmente
```bash
pip install -r requirements.txt
python app.py
# Servidor en http://localhost:5000
```

## Endpoints
| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | / | Estado del servidor |
| GET | /health | Health check Render |
| GET | /clases | Info de las 4 clases |
| POST | /predecir | Clasificar imagen MRI |

## Deploy en Render
1. Subir este repositorio a GitHub
2. Conectar en render.com > New Web Service
3. Build: `pip install -r requirements.txt`
4. Start: `gunicorn app:app`
