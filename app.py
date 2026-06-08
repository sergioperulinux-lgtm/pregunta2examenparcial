# ─────────────────────────────────────────────────────────────
# app.py — Backend Flask | Clasificador Alzheimer CNN
# Deploy en: Render.com
# ─────────────────────────────────────────────────────────────
# Archivos necesarios en esta carpeta:
#   - app.py               (este archivo)
#   - requirements.txt
#   - Procfile
#   - alzheimer_model.keras  ← generado en Google Colab
#   - clases.json            ← generado en Google Colab
# ─────────────────────────────────────────────────────────────

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io, os, base64, json

app = Flask(__name__)
CORS(app)   # Necesario para peticiones desde Flutter / web

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────
MODEL_PATH  = 'alzheimer_model.keras'
CLASES_PATH = 'clases.json'
IMG_SIZE    = 128

# Información clínica para mostrar en la app
INFO_CLASES = {
    'NonDemented': {
        'nombre_display': 'Non Demented',
        'nivel':          0,
        'descripcion':    'Sin deterioro cognitivo detectable. Estructuras cerebrales normales.',
        'color':          '#27ae60'
    },
    'VeryMildDemented': {
        'nombre_display': 'Very Mild Demented',
        'nivel':          1,
        'descripcion':    'Olvidos leves ocasionales. Ligera reducción hipocampal visible.',
        'color':          '#f39c12'
    },
    'MildDemented': {
        'nombre_display': 'Mild Demented',
        'nivel':          2,
        'descripcion':    'Dificultad en memoria reciente. Atrofia hipocampal clara.',
        'color':          '#e67e22'
    },
    'ModerateDemented': {
        'nombre_display': 'Moderate Demented',
        'nivel':          3,
        'descripcion':    'Deterioro cognitivo avanzado. Atrofia cortical significativa.',
        'color':          '#e74c3c'
    }
}

# ─────────────────────────────────────────────────────────────
# CARGAR MODELO Y CLASES AL INICIAR
# ─────────────────────────────────────────────────────────────
modelo         = None
indice_a_clase = None   # {0: 'MildDemented', 1: 'ModerateDemented', ...}

def cargar_recursos():
    global modelo, indice_a_clase

    # Cargar modelo Keras
    if os.path.exists(MODEL_PATH):
        print(f"Cargando modelo desde {MODEL_PATH}...")
        modelo = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Modelo cargado correctamente")
    else:
        print(f"⚠️  {MODEL_PATH} no encontrado — modo demo activo")

    # Cargar mapeo de clases
    if os.path.exists(CLASES_PATH):
        with open(CLASES_PATH, 'r') as f:
            data = json.load(f)
        # Convertir claves a int
        indice_a_clase = {int(k): v for k, v in data.items()}
        print(f"✅ Clases cargadas: {indice_a_clase}")
    else:
        # Fallback: orden alfabético por defecto de Keras
        indice_a_clase = {
            0: 'MildDemented',
            1: 'ModerateDemented',
            2: 'NonDemented',
            3: 'VeryMildDemented'
        }
        print("⚠️  clases.json no encontrado — usando orden por defecto")

cargar_recursos()

# ─────────────────────────────────────────────────────────────
# PREPROCESAMIENTO
# ─────────────────────────────────────────────────────────────
def preprocesar(imagen_bytes):
    """
    Convierte bytes de imagen a tensor listo para la CNN:
      RGB → resize 128×128 → normalizar [0,1] → batch [1,128,128,3]
    """
    img = Image.open(io.BytesIO(imagen_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # [1, 128, 128, 3]

# ─────────────────────────────────────────────────────────────
# RUTAS
# ─────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'mensaje':        'API Clasificador Alzheimer activa',
        'version':        '1.0',
        'modelo_cargado': modelo is not None,
        'clases':         list(indice_a_clase.values()) if indice_a_clase else []
    })


@app.route('/health', methods=['GET'])
def health():
    """Health check requerido por Render"""
    return jsonify({'status': 'ok'}), 200


@app.route('/clases', methods=['GET'])
def get_clases():
    """Devuelve las 4 clases con su información clínica"""
    return jsonify({'clases': INFO_CLASES}), 200


@app.route('/predecir', methods=['POST'])
def predecir():
    """
    Clasifica una imagen MRI de Alzheimer.

    Acepta dos formatos:
      1. multipart/form-data con campo 'imagen'  (archivo directo)
      2. application/json con campo 'imagen_base64' (string base64)

    Retorna:
      {
        clase_predicha,   # nombre de la clase
        confianza,        # porcentaje 0–100
        nivel,            # 0=Normal … 3=Moderado
        descripcion,      # texto clínico
        color,            # hex para la UI
        probabilidades    # {clase: porcentaje} para las 4 clases
      }
    """
    try:
        imagen_bytes = None

        # ── Formato 1: archivo ──────────────────────
        if 'imagen' in request.files:
            imagen_bytes = request.files['imagen'].read()

        # ── Formato 2: base64 (Flutter) ─────────────
        elif request.is_json and 'imagen_base64' in request.json:
            b64 = request.json['imagen_base64']
            if ',' in b64:
                b64 = b64.split(',')[1]
            imagen_bytes = base64.b64decode(b64)

        else:
            return jsonify({'error': 'No se recibió imagen. Usa campo "imagen" o "imagen_base64"'}), 400

        # ── Preprocesar ─────────────────────────────
        tensor = preprocesar(imagen_bytes)

        # ── Inferencia ──────────────────────────────
        if modelo is not None:
            preds = modelo.predict(tensor, verbose=0)[0]
        else:
            # Demo: probabilidades aleatorias
            preds = np.random.dirichlet(np.ones(4))

        # ── Clase ganadora ──────────────────────────
        idx_pred   = int(np.argmax(preds))
        clase_key  = indice_a_clase[idx_pred]
        confianza  = float(preds[idx_pred])
        info       = INFO_CLASES.get(clase_key, {})

        # ── Probabilidades de las 4 clases ──────────
        probs = {
            INFO_CLASES[indice_a_clase[i]]['nombre_display']: round(float(preds[i]) * 100, 2)
            for i in range(len(preds))
        }

        return jsonify({
            'clase_predicha': info.get('nombre_display', clase_key),
            'confianza':      round(confianza * 100, 2),
            'nivel':          info.get('nivel', -1),
            'descripcion':    info.get('descripcion', ''),
            'color':          info.get('color', '#000000'),
            'probabilidades': probs
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
