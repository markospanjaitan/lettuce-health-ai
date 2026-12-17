import os
BASE = os.path.expanduser("~/AIALGVF")
EXT = (".jpg", ".jpeg", ".png")

def pohon(path, tingkat=0, maks=3):
    nama = sorted(d for d in os.listdir(path) if not d.startswith("."))
    folder = [d for d in nama if os.path.isdir(os.path.join(path, d))]
    gambar = [f for f in nama if f.lower().endswith(EXT)]
    lain = [f for f in nama if not os.path.isdir(os.path.join(path, f)) and f not in gambar]
    pad = "    " * tingkat
    for f in lain:
        print("%s%s" % (pad, f))
    if gambar:
        print("%s[%d gambar]" % (pad, len(gambar)))
    for d in folder:
        print("%s%s/" % (pad, d))
        if tingkat < maks:
            pohon(os.path.join(path, d), tingkat + 1, maks)

for top in ["dataset", "crops", "foto_uji", "galeri"]:
    print("=" * 10, top)
    pohon(os.path.join(BASE, top), maks=3)