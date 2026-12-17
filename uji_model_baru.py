import os, numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

m = load_model('crop_model_terbaik.keras')
rows = []
for root, _, files in os.walk('foto_uji'):
    kelas = os.path.basename(root)
    if kelas not in ('healthy', 'bad'):
        continue
    for f in sorted(files):
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            a = np.array(Image.open(os.path.join(root, f)).convert('RGB').resize((224, 224)), dtype='float32')
            s = float(m.predict(preprocess_input(a)[None], verbose=0)[0][0])
            rows.append((f, kelas, s))
            print(f"{f:40s} asli={kelas:8s} skor={s:.4f} -> {'unhealthy' if s >= 0.5 else 'healthy'}")

h = [s for _, k, s in rows if k == 'healthy']
b = [s for _, k, s in rows if k == 'bad']
print("\nJumlah healthy:", len(h), "| bad:", len(b))
if h and b:
    print("Rata-rata skor healthy:", round(float(np.mean(h)), 3))
    print("Rata-rata skor bad    :", round(float(np.mean(b)), 3))
    print("Peluang skor bad > healthy:", round(float(np.mean([sb > sh for sb in b for sh in h])), 3))
    benar = sum((s >= 0.5) == (k == 'bad') for _, k, s in rows)
    print("Benar:", benar, "dari", len(rows))
