"""
Descarga y organiza el dataset Cats vs Dogs desde TensorFlow Datasets.
Uso: python descargar_datos.py [--limite 1000]
"""
import os
import sys
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--limite', type=int, default=2000, help='Imágenes por split (train/val)')
args = parser.parse_args()

try:
    import tensorflow_datasets as tfds
except ImportError:
    print("Instalando tensorflow-datasets...")
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install',
                           'tensorflow-datasets', '--break-system-packages', '-q'])
    import tensorflow_datasets as tfds

from PIL import Image

DATOS_DIR = "datos"
LIMITE    = args.limite

print(f"⬇  Descargando cats_vs_dogs (límite={LIMITE} por split)...")
(train_raw, val_raw), info = tfds.load(
    'cats_vs_dogs',
    split=['train[:80%]', 'train[80%:]'],
    with_info=True,
    as_supervised=True
)

def guardar(dataset, split, limite):
    counters = {0: 0, 1: 0}
    labels   = {0: 'gatos', 1: 'perros'}
    for clase in labels.values():
        os.makedirs(os.path.join(DATOS_DIR, split, clase), exist_ok=True)

    for img_tensor, label_tensor in dataset.shuffle(5000).take(limite * 2):
        lbl = int(label_tensor.numpy())
        if counters[lbl] >= limite:
            if all(v >= limite for v in counters.values()):
                break
            continue
        clase = labels[lbl]
        idx   = counters[lbl]
        path  = os.path.join(DATOS_DIR, split, clase, f"{idx:05d}.jpg")
        img_np = img_tensor.numpy().astype(np.uint8)
        Image.fromarray(img_np).save(path)
        counters[lbl] += 1
        if (counters[0] + counters[1]) % 200 == 0:
            print(f"  {split}: {counters}")

    print(f"✓ {split} — gatos: {counters[0]}, perros: {counters[1]}")

guardar(train_raw, 'train', LIMITE)
guardar(val_raw,   'val',   LIMITE // 5)
print("\nDatos listos en ./datos/")
