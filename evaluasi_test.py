import numpy as np
import keras
from keras.applications.mobilenet_v2 import preprocess_input

m = keras.models.load_model("crop_model_terbaik.keras")
ds = keras.utils.image_dataset_from_directory(
    "crops/test", image_size=(224, 224), batch_size=16, shuffle=False,
    class_names=["healthy", "unhealthy"], label_mode="binary")

y = np.concatenate([b.numpy().ravel() for _, b in ds]).astype(int)
s = m.predict(ds.map(lambda x, b: (preprocess_input(x), b)), verbose=0).ravel()
pred = (s >= 0.5).astype(int)

tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
print("\n=== EVALUASI DATA TEST ===")
print("jumlah potongan   :", len(y))
print("                    pred healthy   pred unhealthy")
print("asli healthy   (%d):  %8d   %8d" % (tn + fp, tn, fp))
print("asli unhealthy (%d):  %8d   %8d" % (fn + tp, fn, tp))
print("akurasi           : %.3f" % ((tn + tp) / len(y)))
print("recall healthy    : %.3f" % (tn / (tn + fp)))
print("recall unhealthy  : %.3f" % (tp / (tp + fn)))
print("tebakan mayoritas : %.3f" % (max(tn + fp, fn + tp) / len(y)))
