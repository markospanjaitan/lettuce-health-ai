import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

p = "dataset/train/images/IMG20250622172928_jpg.rf.7aa388996ccbe17b1506dbbd5a15acf2.jpg"
im = Image.open(p).convert("RGB"); w, h = im.size
x, y, bw, bh = 0.43046875, 0.56171875, 0.8609375, 0.4921875
crop = im.crop((int((x-bw/2)*w), int((y-bh/2)*h), int((x+bw/2)*w), int((y+bh/2)*h)))
crop.save("crop_uji.jpg")
m = load_model("lettuce_health_classifier.h5")
for nama, img in [("foto utuh", im), ("potongan tanaman", crop)]:
    a = np.array(img.resize((224, 224)), dtype="float32")
    s = float(m.predict(preprocess_input(a)[None], verbose=0)[0][0])
    print(nama, "-> skor", round(s, 4), "->", "unhealthy" if s >= 0.5 else "healthy")
