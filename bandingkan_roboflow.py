import os
import csv

LABEL_DIR = "dataset/train/labels"
rows = list(csv.DictReader(open("roboflow_predictions.csv")))

healthy, unhealthy, campuran, tanpa_label = [], [], 0, 0
for r in rows:
    stem = os.path.splitext(r["filename"])[0]
    p = os.path.join(LABEL_DIR, stem + ".txt")
    if not os.path.exists(p):
        tanpa_label += 1
        continue
    kelas = {l.split()[0] for l in open(p) if l.strip()}
    skor = float(r["score"])
    if kelas == {"0"}:
        healthy.append(skor)
    elif kelas == {"1"}:
        unhealthy.append(skor)
    else:
        campuran += 1

print("Foto di CSV             :", len(rows))
print("Hanya healthy           :", len(healthy))
print("Hanya unhealthy         :", len(unhealthy))
print("Campuran (tidak dinilai):", campuran)
print("Tanpa file label        :", tanpa_label)

tn = sum(1 for s in healthy if s < 0.5)
fp = len(healthy) - tn
tp = sum(1 for s in unhealthy if s >= 0.5)
fn = len(unhealthy) - tp
n = len(healthy) + len(unhealthy)

print("\nConfusion matrix (baris = label asli, kolom = prediksi)")
print("                 pred healthy  pred unhealthy")
print("asli healthy     %12d  %14d" % (tn, fp))
print("asli unhealthy   %12d  %14d" % (fn, tp))
print("\nAkurasi              : %.3f" % ((tn + tp) / n))
print("Recall healthy       : %.3f" % (tn / len(healthy)))
print("Recall unhealthy     : %.3f" % (tp / len(unhealthy)))
print("Tebakan 'semua unhealthy' akan benar: %.3f" % (len(unhealthy) / n))
print("Rata-rata skor healthy  : %.4f" % (sum(healthy) / len(healthy)))
print("Rata-rata skor unhealthy: %.4f" % (sum(unhealthy) / len(unhealthy)))
pasangan = [(u, h) for u in unhealthy for h in healthy]
lebih = sum(1 for u, h in pasangan if u > h)
print("Pasangan skor unhealthy > healthy: %.3f (0,5 = acak, 1,0 = sempurna)" % (lebih / len(pasangan)))
