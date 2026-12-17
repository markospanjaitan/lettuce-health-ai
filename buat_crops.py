import os
from collections import Counter
from PIL import Image

BASE, OUT = "dataset", "crops"
NAMA = {"0": "healthy", "1": "unhealthy"}
MIN_PX = 40
cnt, kecil, asli = Counter(), 0, {}

for split in ["train", "valid", "test"]:
    img_dir = f"{BASE}/{split}/images"
    lab_dir = f"{BASE}/{split}/labels"
    if not os.path.isdir(img_dir):
        print("tidak ada split:", split)
        continue
    asli[split] = set()
    for f in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        asli[split].add(stem.split(".rf.")[0])
        lp = os.path.join(lab_dir, stem + ".txt")
        if not os.path.exists(lp):
            continue
        im = Image.open(os.path.join(img_dir, f)).convert("RGB")
        w, h = im.size
        for i, line in enumerate(open(lp)):
            p = line.split()
            if len(p) < 5 or p[0] not in NAMA:
                continue
            x, y, bw, bh = map(float, p[1:5])
            bw, bh = bw * 1.1, bh * 1.1
            x0, y0 = max(0, int((x - bw / 2) * w)), max(0, int((y - bh / 2) * h))
            x1, y1 = min(w, int((x + bw / 2) * w)), min(h, int((y + bh / 2) * h))
            if x1 - x0 < MIN_PX or y1 - y0 < MIN_PX:
                kecil += 1
                continue
            d = f"{OUT}/{split}/{NAMA[p[0]]}"
            os.makedirs(d, exist_ok=True)
            im.crop((x0, y0, x1, y1)).save(f"{d}/{stem}_{i}.jpg", quality=92)
            cnt[(split, NAMA[p[0]])] += 1

print("\nJumlah potongan per split dan kelas:")
for s in ["train", "valid", "test"]:
    print("%-6s healthy=%-5d unhealthy=%-5d" % (s, cnt[(s, "healthy")], cnt[(s, "unhealthy")]))
print("Dilewati karena terlalu kecil (<%d px): %d" % (MIN_PX, kecil))

print("\nFoto asli yang sama muncul di dua split (kebocoran):")
for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
    if a in asli and b in asli:
        print("%s & %s: %d" % (a, b, len(asli[a] & asli[b])))
