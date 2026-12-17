import os
import csv
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = (224, 224)
model = load_model('lettuce_health_classifier.h5')

foto_dir = "foto_uji"

def preprocess_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = preprocess_input(img)
    return img

image_files = sorted(
    os.path.join(foto_dir, f) for f in os.listdir(foto_dir)
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
)

results = []
for img_path in image_files:
    img = preprocess_image(img_path)
    img = tf.expand_dims(img, axis=0)
    pred = model.predict(img, verbose=0)[0][0]
    label = "healthy" if pred < 0.5 else "bad"
    results.append([os.path.basename(img_path), label, float(pred)])
    print(os.path.basename(img_path), label, round(float(pred), 4))

with open('foto_uji_predictions.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['filename', 'predicted_label', 'score'])
    writer.writerows(results)

print("Selesai. Hasil disimpan ke foto_uji_predictions.csv")
