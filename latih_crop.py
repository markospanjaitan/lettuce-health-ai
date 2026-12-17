import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

tf.keras.utils.set_random_seed(42)
IMG, BATCH = (224, 224), 16


def muat(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        "crops/" + split, labels="inferred", label_mode="binary",
        class_names=["healthy", "unhealthy"], image_size=IMG,
        batch_size=BATCH, shuffle=shuffle, seed=42)


prep = lambda x, y: (preprocess_input(x), y)
train = muat("train", True).map(prep).prefetch(2)
val = muat("valid", False).map(prep).prefetch(2)
test = muat("test", False).map(prep)

aug = models.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.1),
                         layers.RandomZoom(0.1), layers.RandomContrast(0.1)])
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base.trainable = False
inp = layers.Input((224, 224, 3))
x = aug(inp)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inp, out)

ckpt = callbacks.ModelCheckpoint("crop_model_terbaik.keras", monitor="val_accuracy",
                                 save_best_only=True, verbose=1)

print("=== Tahap 1: latih lapisan akhir ===")
model.compile(optimizer=optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=4, callbacks=[ckpt], verbose=2)

print("=== Tahap 2: fine-tuning 30 lapisan teratas ===")
base.trainable = True
for l in base.layers[:-30]:
    l.trainable = False
model.compile(optimizer=optimizers.Adam(3e-5), loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=8, callbacks=[ckpt], verbose=2)

print("=== Evaluasi di data TEST (model terbaik menurut valid) ===")
best = models.load_model("crop_model_terbaik.keras")
y = np.concatenate([b.numpy().ravel() for _, b in test]).astype(int)
s = best.predict(test, verbose=0).ravel()
pred = (s >= 0.5).astype(int)
tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
print("                 pred healthy  pred unhealthy")
print("asli healthy     %12d  %14d" % (tn, fp))
print("asli unhealthy   %12d  %14d" % (fn, tp))
print("Akurasi          : %.3f" % ((tn + tp) / len(y)))
print("Recall healthy   : %.3f" % (tn / (tn + fp)))
print("Recall unhealthy : %.3f" % (tp / (tp + fn)))
print("Tebakan kelas mayoritas: %.3f" % (max((y == 0).sum(), (y == 1).sum()) / len(y)))
print("Pasangan skor unhealthy > healthy: %.3f (0,5 = acak, 1,0 = sempurna)"
      % (s[y == 1][:, None] > s[y == 0][None, :]).mean())
