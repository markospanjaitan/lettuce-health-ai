import os
import csv
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = (224, 224)
BASE = "foto_uji"
model = load_model("lettuce_health_classifier.h5")


def preprocess_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = preprocess_input(img)
    return img


rows = []
for true_label in ["healthy", "bad"]:
    folder = os.path.join(BASE, true_label)
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith((".jpg", ".jpeg")):
            continue
        img = preprocess_image(os.path.join(folder, f))
        img = tf.expand_dims(img, axis=0)
        score = float(model.predict(img, verbose=0)[0][0])
        pred = "healthy" if score < 0.5 else "bad"
        rows.append([f, true_label, pred, score])

print("\n%-26s %-9s %-9s %-7s %s" % ("file", "label", "prediksi", "skor", "cocok"))
for r in rows:
    print("%-26s %-9s %-9s %.4f  %s" % (r[0], r[1], r[2], r[3], "ya" if r[1] == r[2] else "TIDAK"))

benar = sum(1 for r in rows if r[1] == r[2])
print("\nCocok pada ambang 0,5: %d dari %d" % (benar, len(rows)))

h = [r[3] for r in rows if r[1] == "healthy"]
b = [r[3] for r in rows if r[1] == "bad"]
print("Rata-rata skor healthy: %.4f" % (sum(h) / len(h)))
print("Rata-rata skor bad    : %.4f" % (sum(b) / len(b)))

pasangan = [(x, y) for x in b for y in h]
lebih = sum(1 for x, y in pasangan if x > y)
print("Pasangan (bad, healthy) dengan skor bad lebih tinggi: %d dari %d" % (lebih, len(pasangan)))

with open("hasil_foto_uji.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["filename", "label_manual", "prediksi", "skor"])
    w.writerows(rows)
print("Disimpan ke hasil_foto_uji.csv")
