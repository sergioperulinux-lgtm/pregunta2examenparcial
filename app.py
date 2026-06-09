# app.py — Backend Flask | Clasificador Alzheimer CNN
# CORS configurado correctamente para Flutter Web

from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
import numpy as np
from PIL import Image
import io, os, base64, json

app = Flask(__name__)

# ── CORS definitivo: permite CUALQUIER origen ──────────────────
# Necesario para que Flutter Web (localhost o Vercel) pueda
# hacer peticiones a este backend en Render
CORS(app, resources={
    r"/*": {
        "origins": "*",
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})

# ── Responder OPTIONS manualmente (preflight del navegador) ────
@app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        res = make_response()
        res.headers["Access-Control-Allow-Origin"]  = "*"
        res.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        res.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        res.headers["Access-Control-Max-Age"]       = "3600"
        return res, 200

# ── Agregar CORS headers en TODAS las respuestas ───────────────
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────
MODEL_PATH  = 'alzheimer_model.keras'
CLASES_PATH = 'clases.json'
IMG_SIZE    = 128

INFO_CLASES = {
    'NonDemented': {
        'nombre_display': 'Non Demented',
        'nivel': 0,
        'descripcion': 'Sin deterioro cognitivo detectable. Estructuras cerebrales normales.',
        'color': '#27ae60'
    },
    'VeryMildDemented': {
        'nombre_display': 'Very Mild Demented',
        'nivel': 1,
        'descripcion': 'Olvidos leves ocasionales. Ligera reducción hipocampal visible.',
        'color': '#f39c12'
    },
    'MildDemented': {
        'nombre_display': 'Mild Demented',
        'nivel': 2,
        'descripcion': 'Dificultad en memoria reciente. Atrofia hipocampal clara.',
        'color': '#e67e22'
    },
    'ModerateDemented': {
        'nombre_display': 'Moderate Demented',
        'nivel': 3,
        'descripcion': 'Deterioro cognitivo avanzado. Atrofia cortical significativa.',
        'color': '#e74c3c'
    }
}

# ─────────────────────────────────────────────────────────────
# CARGA LAZY DEL MODELO (evita OOM en Render Free)
# ─────────────────────────────────────────────────────────────
_modelo         = None
_indice_a_clase = None

def get_modelo():
    global _modelo, _indice_a_clase

    if _modelo is None:
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        print("Cargando modelo...")
        _modelo = tf.keras.models.load_model(MODEL_PATH)
        print("Modelo cargado OK")

    if _indice_a_clase is None:
        if os.path.exists(CLASES_PATH):
            with open(CLASES_PATH, 'r') as f:
                data = json.load(f)
            _indice_a_clase = {int(k): v for k, v in data.items()}
        else:
            _indice_a_clase = {
                0: 'MildDemented',
                1: 'ModerateDemented',
                2: 'NonDemented',
                3: 'VeryMildDemented'
            }

    return _modelo, _indice_a_clase

# ─────────────────────────────────────────────────────────────
# PREPROCESAMIENTO
# ─────────────────────────────────────────────────────────────
def preprocesar(imagen_bytes):
    img = Image.open(io.BytesIO(imagen_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

# ─────────────────────────────────────────────────────────────
# RUTAS
# ─────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'mensaje': 'API Clasificador Alzheimer activa',
        'version': '3.0',
        'status':  'ok'
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200

@app.route('/clases', methods=['GET'])
def get_clases():
    return jsonify({'clases': INFO_CLASES}), 200

@app.route('/predecir', methods=['POST', 'OPTIONS'])
def predecir():
    if request.method == 'OPTIONS':
        return jsonify({}), 200

    try:
        imagen_bytes = None

        if 'imagen' in request.files:
            imagen_bytes = request.files['imagen'].read()
        elif request.is_json and 'imagen_base64' in request.json:
            b64 = request.json['imagen_base64']
            if ',' in b64:
                b64 = b64.split(',')[1]
            imagen_bytes = base64.b64decode(b64)
        else:
            return jsonify({'error': 'No se recibió imagen'}), 400

        tensor = preprocesar(imagen_bytes)
        modelo, indice_a_clase = get_modelo()
        preds = modelo.predict(tensor, verbose=0)[0]

        idx      = int(np.argmax(preds))
        clase_key = indice_a_clase[idx]
        info      = INFO_CLASES.get(clase_key, {})

        probs = {
            INFO_CLASES[indice_a_clase[i]]['nombre_display']: round(float(preds[i]) * 100, 2)
            for i in range(len(preds))
        }

        return jsonify({
            'clase_predicha': info.get('nombre_display', clase_key),
            'confianza':      round(float(preds[idx]) * 100, 2),
            'nivel':          info.get('nivel', -1),
            'descripcion':    info.get('descripcion', ''),
            'color':          info.get('color', '#000'),
            'probabilidades': probs
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
