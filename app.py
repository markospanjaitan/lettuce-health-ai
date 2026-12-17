import numpy as np
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

m = load_model('crop_model_terbaik.keras')

def cek(img):
    if img is None:
        return "Unggah foto dulu."
    a = np.array(img.convert('RGB').resize((224, 224)), dtype='float32')
    s = float(m.predict(preprocess_input(a)[None], verbose=0)[0][0])
    label = 'UNHEALTHY (tidak sehat)' if s >= 0.5 else 'HEALTHY (sehat)'
    return f"{label}\nskor = {s:.4f}  (skor >= 0,5 berarti unhealthy)"

demo = gr.Interface(
    fn=cek,
    inputs=gr.Image(type='pil', label='Foto selada (satu tanaman, jelas)'),
    outputs=gr.Textbox(label='Hasil'),
    title='Klasifikasi Kesehatan Selada (MobileNetV2)',
    description='Model dilatih pada potongan satu tanaman. Hasil pada foto banyak tanaman kurang bisa dipercaya.',
    flagging_mode='never',
)
demo.launch(server_name='127.0.0.1', server_port=7860)
