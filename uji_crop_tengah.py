import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

p = "foto_uji/healthy/20211017_111840.jpg"
im = Image.open(p).convert("RGB"); w, h = im.size
m = load_model("crop_model_terbaik.keras")

def skor(img):
    a = np.array(img.resize((224, 224)), dtype="float32")
    return float(m.predict(preprocess_input(a)[None], verbose=0)[0][0])

print("ukuran foto:", w, "x", h)
print("foto utuh      :", round(skor(im), 4))
for f in (0.8, 0.6):
    c = im.crop((int(w*(1-f)/2), int(h*(1-f)/2), int(w*(1+f)/2), int(h*(1+f)/2)))
    print("tengah %d%%     : %.4f" % (f*100, skor(c)))
