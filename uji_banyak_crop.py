import os
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

m = load_model("crop_model_terbaik.keras")

def skor(img):
    a = np.array(img.resize((224, 224)), dtype="float32")
    return float(m.predict(preprocess_input(a)[None], verbose=0)[0][0])

FAK = [1.0, 0.8, 0.6]
benar = {f: 0 for f in FAK}
n = 0
print("%-24s %-9s" % ("file", "label") + "".join("%9s" % ("%d%%" % (f * 100)) for f in FAK))
for label in ["healthy", "bad"]:
    d = os.path.join("foto_uji", label)
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith((".jpg", ".jpeg")):
            continue
        im = Image.open(os.path.join(d, fn)).convert("RGB")
        w, h = im.size
        baris = "%-24s %-9s" % (fn[:24], label)
        n += 1
        for f in FAK:
            c = im.crop((int(w * (1 - f) / 2), int(h * (1 - f) / 2),
                         int(w * (1 + f) / 2), int(h * (1 + f) / 2)))
            s = skor(c)
            ok = (s >= 0.5) == (label == "bad")
            benar[f] += int(ok)
            baris += "%7.3f%s" % (s, "✓" if ok else "✗")
        print(baris)
print("\nBenar dari", n, ":", {"%d%%" % (f * 100): benar[f] for f in FAK})
