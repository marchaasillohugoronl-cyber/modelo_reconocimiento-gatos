"""
Clasificador Perros vs Gatos
Transfer Learning con MobileNetV2 + TensorFlow
"""
import os
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuración ─────────────────────────────────────────────────────────────
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS_FT  = 5   # fine-tuning inicial (capas congeladas)
EPOCHS_UN  = 5   # fine-tuning con capas descongeladas
DATOS_DIR  = "datos"
MODELO_DIR = "modelo"

os.makedirs(MODELO_DIR, exist_ok=True)

# ── Descargar datos de muestra si no existen ───────────────────────────────────
def descargar_datos():
    """Descarga el dataset de Oxford Pets o usa datos propios si existen."""
    train_cats = os.path.join(DATOS_DIR, "train", "gatos")
    train_dogs = os.path.join(DATOS_DIR, "train", "perros")

    # Cuenta imágenes existentes
    cats_count = len([f for f in os.listdir(train_cats) if f.lower().endswith(('.jpg','.jpeg','.png'))]) if os.path.exists(train_cats) else 0
    dogs_count = len([f for f in os.listdir(train_dogs) if f.lower().endswith(('.jpg','.jpeg','.png'))]) if os.path.exists(train_dogs) else 0

    if cats_count >= 10 and dogs_count >= 10:
        print(f"✓ Datos encontrados: {cats_count} gatos, {dogs_count} perros")
        return

    print("⬇  Descargando dataset Cats vs Dogs (TensorFlow Datasets)...")
    try:
        import tensorflow_datasets as tfds

        dataset, info = tfds.load('cats_vs_dogs', split=['train[:80%]', 'train[80%:]'],
                                   with_info=True, as_supervised=True)
        train_ds, val_ds = dataset

        os.makedirs(os.path.join(DATOS_DIR, "train", "gatos"), exist_ok=True)
        os.makedirs(os.path.join(DATOS_DIR, "train", "perros"), exist_ok=True)
        os.makedirs(os.path.join(DATOS_DIR, "val", "gatos"), exist_ok=True)
        os.makedirs(os.path.join(DATOS_DIR, "val", "perros"), exist_ok=True)

        from PIL import Image
        import io

        def guardar_ds(ds, split):
            cat_i = dog_i = 0
            for img, label in ds.take(2000):
                img_np = img.numpy().astype(np.uint8)
                pil_img = Image.fromarray(img_np)
                clase = "gatos" if label.numpy() == 0 else "perros"
                idx   = cat_i if clase == "gatos" else dog_i
                path  = os.path.join(DATOS_DIR, split, clase, f"{idx:05d}.jpg")
                pil_img.save(path)
                if clase == "gatos": cat_i += 1
                else: dog_i += 1
            print(f"  {split}: {cat_i} gatos, {dog_i} perros")

        guardar_ds(train_ds, "train")
        guardar_ds(val_ds,   "val")
        print("✓ Dataset descargado y organizado")

    except ImportError:
        print("⚠  tensorflow_datasets no instalado.")
        print("   Coloca imágenes manualmente en:")
        print(f"   {DATOS_DIR}/train/gatos/  y  {DATOS_DIR}/train/perros/")
        print(f"   {DATOS_DIR}/val/gatos/    y  {DATOS_DIR}/val/perros/")
        print()
        print("   O instala con:  pip install tensorflow-datasets --break-system-packages")
        sys.exit(1)


# ── Generadores de datos con augmentation ─────────────────────────────────────
def crear_generadores():
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    val_gen = ImageDataGenerator(rescale=1./255)

    train_ds = train_gen.flow_from_directory(
        os.path.join(DATOS_DIR, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )
    val_ds = val_gen.flow_from_directory(
        os.path.join(DATOS_DIR, "val"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )
    return train_ds, val_ds


# ── Construcción del modelo ────────────────────────────────────────────────────
def construir_modelo():
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    base.trainable = False  # congelar pesos pre-entrenados

    modelo = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')   # 0=gato, 1=perro
    ])

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return modelo, base


# ── Entrenamiento ──────────────────────────────────────────────────────────────
def entrenar():
    descargar_datos()
    train_ds, val_ds = crear_generadores()

    # Guarda el índice de clases
    clases = train_ds.class_indices
    print(f"\nClases: {clases}")
    with open(os.path.join(MODELO_DIR, "clases.json"), "w") as f:
        json.dump(clases, f)

    modelo, base = construir_modelo()
    modelo.summary()

    # ── Fase 1: capas base congeladas ──────────────────────────────────────────
    print("\n🔒 Fase 1: entrenando solo la cabeza clasificadora...")
    cb = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1)
    ]
    h1 = modelo.fit(train_ds, epochs=EPOCHS_FT, validation_data=val_ds, callbacks=cb)

    # ── Fase 2: fine-tuning últimas capas del base ─────────────────────────────
    print("\n🔓 Fase 2: fine-tuning descongelando últimas 30 capas...")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    h2 = modelo.fit(train_ds, epochs=EPOCHS_UN, validation_data=val_ds, callbacks=cb)

    # ── Guardar modelo ─────────────────────────────────────────────────────────
    modelo_path = os.path.join(MODELO_DIR, "perros_gatos.keras")
    modelo.save(modelo_path)
    print(f"\n✓ Modelo guardado en {modelo_path}")

    # ── Gráfica de entrenamiento ───────────────────────────────────────────────
    acc  = h1.history['accuracy']  + h2.history['accuracy']
    vacc = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss = h1.history['loss']      + h2.history['loss']
    vloss= h1.history['val_loss']  + h2.history['val_loss']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(acc, label='Train'); ax1.plot(vacc, label='Val')
    ax1.set_title('Precisión'); ax1.legend(); ax1.grid(True)
    ax2.plot(loss, label='Train'); ax2.plot(vloss, label='Val')
    ax2.set_title('Pérdida'); ax2.legend(); ax2.grid(True)
    plt.savefig(os.path.join(MODELO_DIR, "entrenamiento.png"), dpi=120, bbox_inches='tight')
    print(f"✓ Gráfica guardada en modelo/entrenamiento.png")

    # ── Convertir a TensorFlow.js ──────────────────────────────────────────────
    print("\n🌐 Convirtiendo a TensorFlow.js para despliegue web...")
    try:
        import subprocess
        tfjs_dir = os.path.join("web", "static", "modelo_tfjs")
        os.makedirs(tfjs_dir, exist_ok=True)
        result = subprocess.run(
            ["tensorflowjs_converter",
             "--input_format=keras",
             modelo_path,
             tfjs_dir],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"✓ Modelo TF.js guardado en {tfjs_dir}/")
        else:
            print(f"⚠  Error conversión: {result.stderr}")
            print("   Ejecuta manualmente: tensorflowjs_converter --input_format=keras modelo/perros_gatos.keras web/static/modelo_tfjs/")
    except FileNotFoundError:
        print("⚠  tensorflowjs_converter no encontrado. Instala: pip install tensorflowjs --break-system-packages")

    val_loss, val_acc = modelo.evaluate(val_ds, verbose=0)
    print(f"\n📊 Resultado final — Pérdida: {val_loss:.4f} | Precisión: {val_acc*100:.1f}%")
    return modelo


# ── Predicción individual ──────────────────────────────────────────────────────
def predecir(imagen_path: str, modelo_path: str = "modelo/perros_gatos.keras"):
    from tensorflow.keras.preprocessing import image as kimage

    modelo = tf.keras.models.load_model(modelo_path)
    with open("modelo/clases.json") as f:
        clases = json.load(f)
    idx_a_clase = {v: k for k, v in clases.items()}

    img = kimage.load_img(imagen_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = kimage.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    prob = float(modelo.predict(arr, verbose=0)[0][0])
    clase_idx = 1 if prob > 0.5 else 0
    clase = idx_a_clase[clase_idx]
    confianza = prob if clase_idx == 1 else 1 - prob

    print(f"\n🐾 Predicción: {clase.upper()} ({confianza*100:.1f}% de confianza)")
    return clase, confianza


if __name__ == "__main__":
    if len(sys.argv) == 2 and os.path.isfile(sys.argv[1]):
        predecir(sys.argv[1])
    else:
        entrenar()
