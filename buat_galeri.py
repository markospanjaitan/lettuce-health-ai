import os, csv
from PIL import Image, ImageDraw

IMG_DIR = "dataset/train/images"
LAB_DIR = "dataset/train/labels"
OUT = "galeri"
os.makedirs(OUT, exist_ok=True)

pred = {r["filename"]: (r["predicted_label"], float(r["score"]))
        for r in csv.DictReader(open("roboflow_predictions.csv"))}
WARNA = {"0": (0, 200, 0), "1": (230, 0, 0)}

cards = []
for f in sorted(os.listdir(IMG_DIR)):
    if not f.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    img = Image.open(os.path.join(IMG_DIR, f)).convert("RGB")
    w, h = img.size
    d = ImageDraw.Draw(img)
    kelas = []
    lab = os.path.join(LAB_DIR, os.path.splitext(f)[0] + ".txt")
    if os.path.exists(lab):
        for line in open(lab):
            p = line.split()
            if len(p) < 5:
                continue
            c = p[0]
            x, y, bw, bh = map(float, p[1:5])
            kelas.append(c)
            d.rectangle([(x - bw / 2) * w, (y - bh / 2) * h,
                         (x + bw / 2) * w, (y + bh / 2) * h],
                        outline=WARNA.get(c, (255, 255, 0)), width=4)
    img.thumbnail((420, 420))
    img.save(os.path.join(OUT, f), quality=85)

    n0, n1 = kelas.count("0"), kelas.count("1")
    grup = "campuran" if (n0 and n1) else ("healthy" if n0 else "unhealthy")
    pl, sk = pred.get(f, ("-", 0.0))
    cards.append(
        '<div class="k" data-g="%s"><img src="%s" loading="lazy">'
        '<p><b>Label:</b> %d healthy, %d unhealthy (%s)<br>'
        '<b>Prediksi model:</b> %s (skor %.2f)<br><small>%s</small></p></div>'
        % (grup, f, n0, n1, grup, pl, sk, f[:40]))

page = """<!doctype html><meta charset="utf-8"><title>Galeri dataset</title>
<style>
body{font-family:sans-serif;margin:16px;background:#f4f4f4}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.k{background:#fff;padding:8px;border-radius:6px}
.k img{width:100%;display:block}
.k p{font-size:13px;margin:6px 0 0}
</style>
<h2>Galeri dataset Roboflow (521 foto)</h2>
<p>Kotak hijau = healthy, merah = unhealthy (label asli dataset).</p>
<select onchange="var v=this.value;document.querySelectorAll('.k').forEach(function(e){e.style.display=(v=='semua'||e.dataset.g==v)?'':'none'})">
<option value="semua">Semua</option><option value="healthy">Hanya healthy</option>
<option value="unhealthy">Hanya unhealthy</option><option value="campuran">Campuran</option></select>
<div class="g">""" + "".join(cards) + "</div>"
open(os.path.join(OUT, "index.html"), "w").write(page)
print("Selesai:", len(cards), "foto -> galeri/index.html")
