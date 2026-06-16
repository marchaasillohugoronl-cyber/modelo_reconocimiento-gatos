"""
Servidor Flask para el clasificador Perros vs Gatos
Permite subir imágenes y obtener predicciones via API REST
"""
import os
import io
import json
import base64
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import tensorflow as tf

app = Flask(__name__, static_folder='static', static_url_path='/static')

IMG_SIZE    = 224
MODELO_PATH = os.path.join(os.path.dirname(__file__), '..', 'modelo', 'perros_gatos.keras')
CLASES_PATH = os.path.join(os.path.dirname(__file__), '..', 'modelo', 'clases.json')

# Carga el modelo una sola vez al arrancar
modelo     = None
idx_a_clase = {}

def cargar_modelo():
    global modelo, idx_a_clase
    if not os.path.exists(MODELO_PATH):
        print("⚠  Modelo no encontrado. Ejecuta primero: python entrenar.py")
        return False
    print("⏳ Cargando modelo...")
    modelo = tf.keras.models.load_model(MODELO_PATH)
    with open(CLASES_PATH) as f:
        clases = json.load(f)
    idx_a_clase = {v: k for k, v in clases.items()}
    print("✓ Modelo cargado")
    return True


def preprocesar_imagen(img: Image.Image) -> np.ndarray:
    img = img.convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/predecir', methods=['POST'])
def predecir():
    """Recibe imagen (multipart o base64) y devuelve la predicción."""
    if modelo is None:
        return jsonify({'error': 'Modelo no cargado. Ejecuta primero: python entrenar.py'}), 503

    try:
        # Soporte multipart/form-data
        if 'imagen' in request.files:
            file = request.files['imagen']
            img  = Image.open(file.stream)
        # Soporte JSON con base64
        elif request.is_json and 'imagen_b64' in request.json:
            data = base64.b64decode(request.json['imagen_b64'])
            img  = Image.open(io.BytesIO(data))
        else:
            return jsonify({'error': 'Envía la imagen como "imagen" (form) o "imagen_b64" (JSON base64)'}), 400

        arr  = preprocesar_imagen(img)
        prob = float(modelo.predict(arr, verbose=0)[0][0])

        clase_idx  = 1 if prob > 0.5 else 0
        clase      = idx_a_clase.get(clase_idx, str(clase_idx))
        confianza  = prob if clase_idx == 1 else 1 - prob

        return jsonify({
            'clase'      : clase,
            'confianza'  : round(confianza * 100, 2),
            'probabilidad': {
                idx_a_clase.get(0, '0'): round((1 - prob) * 100, 2),
                idx_a_clase.get(1, '1'): round(prob * 100, 2)
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/estado')
def estado():
    return jsonify({'modelo_cargado': modelo is not None})


if __name__ == '__main__':
    cargar_modelo()
    port = int(os.environ.get('PORT', 5000))
    print(f"\n🌐 Servidor en http://localhost:{port}\n")
    app.run(host='0.0.0.0', port=port, debug=False)
else:
    # Gunicorn: cargar modelo al importar el módulo
    cargar_modelo()
