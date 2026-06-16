"""
Conversor Keras 3 → TF.js LayersModel sin depender del paquete tensorflowjs.
Traduce el config de Keras 3 a formato Keras 2 que TF.js entiende.

Uso: python3 keras2tfjs.py [modelo.keras] [directorio_salida]
"""
import os
import sys
import json
import shutil
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

MODELO_PATH = sys.argv[1] if len(sys.argv) > 1 else "modelo/perros_gatos.keras"
OUT_DIR     = sys.argv[2] if len(sys.argv) > 2 else "web/static/modelo_tfjs"
os.makedirs(OUT_DIR, exist_ok=True)


# ── Helpers de traducción de config ──────────────────────────────────────────

def _keras_history(ref):
    """
    Extrae (nombre, node_idx, tensor_idx) de una referencia de Keras 3.
    Keras 3 usa:  {"class_name": "__keras_tensor__", "config": {"keras_history": [...]}}
    o también:    {"keras_history": [...]}  (formato antiguo)
    """
    if not isinstance(ref, dict):
        return None
    # Formato Keras 3 estándar
    if ref.get("class_name") == "__keras_tensor__":
        h = ref.get("config", {}).get("keras_history")
        if h:
            return h[0], h[1], h[2]
    # Formato alternativo directo
    if "keras_history" in ref:
        h = ref["keras_history"]
        return h[0], h[1], h[2]
    return None

def _inbound_nodes_k3_to_k2(inbound_nodes_k3):
    """
    Keras 3: [{"args": [<keras_tensor>], "kwargs": {...}}]
    Keras 2: [["layer", 0, 0, {}]]           (single input)
             [[["l1",0,0,{}],["l2",0,0,{}]]] (multi input)
    """
    result = []
    for node in inbound_nodes_k3:
        if not isinstance(node, dict):
            result.append(node)
            continue
        args = node.get("args", [])
        refs = []
        for a in args:
            if isinstance(a, list):           # lista de tensores (multi-input)
                for item in a:
                    h = _keras_history(item)
                    if h:
                        refs.append(list(h) + [{}])
            else:
                h = _keras_history(a)
                if h:
                    refs.append(list(h) + [{}])

        if len(refs) == 1:
            result.append(refs[0])
        elif len(refs) > 1:
            result.append(refs)
    return result

def _clean_layer_config(cfg: dict) -> dict:
    """
    Limpia el config de una capa para que sea compatible con Keras 2 / TF.js:
    - dtype: {"class_name": "DTypePolicy", "config": {"name": "float32"}} → "float32"
    - Elimina claves desconocidas para TF.js (optional, build_config, etc.)
    """
    clean = {}
    for k, v in cfg.items():
        if k in ("optional",):          # claves que TF.js no conoce
            continue
        if k == "dtype" and isinstance(v, dict):
            # Keras 3 DTypePolicy → string
            name = v.get("config", {}).get("name", "float32")
            clean[k] = name
        elif isinstance(v, dict) and v.get("class_name") == "DTypePolicy":
            clean[k] = v.get("config", {}).get("name", "float32")
        else:
            clean[k] = v
    return clean

def _layer_k3_to_k2(layer_k3):
    """Convierte un dict de capa de Keras 3 a Keras 2."""
    inbound_raw = layer_k3.get("inbound_nodes", [])
    inbound_k2  = _inbound_nodes_k3_to_k2(inbound_raw)
    cfg_clean   = _clean_layer_config(layer_k3.get("config", {}))

    return {
        "class_name":    layer_k3.get("class_name", ""),
        "config":        cfg_clean,
        "name":          layer_k3.get("name", ""),
        "inbound_nodes": inbound_k2,
    }

def _io_refs_k3_to_k2(refs):
    """
    input_layers / output_layers:
    Keras 3: [{"keras_history": ["layer", 0, 0]}]
    Keras 2: [["layer", 0, 0]]
    """
    out = []
    for r in refs:
        if isinstance(r, list):
            out.append(r)
        else:
            h = _keras_history(r)
            out.append(list(h) if h else r)
    return out

def translate_config(config_k3, class_name):
    """Traduce el config completo del modelo de Keras 3 a Keras 2."""
    if class_name == "Sequential":
        layers_k2 = []
        for l in config_k3.get("layers", []):
            layers_k2.append(_layer_k3_to_k2(l))
        return {
            "name":     config_k3.get("name", "sequential"),
            "trainable": config_k3.get("trainable", True),
            "dtype":    "float32",
            "layers":   layers_k2,
        }

    # Functional / Model
    layers_k2 = [_layer_k3_to_k2(l) for l in config_k3.get("layers", [])]
    input_refs  = _io_refs_k3_to_k2(config_k3.get("input_layers", []))
    output_refs = _io_refs_k3_to_k2(config_k3.get("output_layers", []))

    return {
        "name":          config_k3.get("name", "model"),
        "trainable":     config_k3.get("trainable", True),
        "dtype":         "float32",
        "layers":        layers_k2,
        "input_layers":  input_refs,
        "output_layers": output_refs,
    }


# ── Nombre de pesos compatible con TF.js ────────────────────────────────────

def tfjs_weight_name(keras_name: str) -> str:
    """
    Keras 3:  "conv2d/conv2d/kernel:0"
    TF.js:    "conv2d/kernel"
    """
    name = keras_name.removesuffix(":0")
    parts = name.split("/")
    # Eliminar prefijo duplicado: ["conv2d","conv2d","kernel"] → ["conv2d","kernel"]
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return "/".join(parts)


# ── Main ─────────────────────────────────────────────────────────────────────

print(f"📦 Cargando {MODELO_PATH}...")
modelo = tf.keras.models.load_model(MODELO_PATH)

# Pesos
weight_specs = []
raw_bytes    = bytearray()
for layer in modelo.layers:
    for w in layer.weights:
        arr  = w.numpy().astype(np.float32)
        name = tfjs_weight_name(w.name)
        weight_specs.append({"name": name, "shape": list(arr.shape), "dtype": "float32"})
        raw_bytes.extend(arr.tobytes())

bin_name = "group1-shard1of1.bin"
with open(os.path.join(OUT_DIR, bin_name), "wb") as f:
    f.write(raw_bytes)
print(f"✓ Pesos: {len(raw_bytes)//1024} KB, {len(weight_specs)} tensores")

# Config traducido
raw_config  = modelo.get_config()
class_name  = modelo.__class__.__name__
config_k2   = translate_config(raw_config, class_name)
keras_ver   = getattr(tf.keras, "__version__", "3.x")

model_json = {
    "format":       "layers-model",
    "generatedBy":  f"keras {keras_ver}",
    "convertedBy":  "keras2tfjs.py",
    "modelTopology": {
        "class_name":   class_name,
        "config":       config_k2,
        "keras_version": keras_ver,
        "backend":      "tensorflow"
    },
    "weightsManifest": [{
        "paths":   [bin_name],
        "weights": weight_specs
    }]
}

json_path = os.path.join(OUT_DIR, "model.json")
with open(json_path, "w") as f:
    json.dump(model_json, f)
print(f"✓ model.json generado (Keras 2 format)")

# clases.json
src = "modelo/clases.json"
if os.path.exists(src):
    shutil.copy(src, os.path.join(OUT_DIR, "clases.json"))
    print(f"✓ clases.json copiado")

print(f"\n🌐 Archivos en {OUT_DIR}/")
for f in sorted(os.listdir(OUT_DIR)):
    size = os.path.getsize(os.path.join(OUT_DIR, f))
    print(f"   {f:40s} {size//1024:>5} KB")
