"""Uji alur lengkap TANPA Streamlit: foto -> deteksi -> 8 petak -> model -> hasil.
Pemakaian:  python uji_alur.py foto1.jpg foto2.jpg ...
Dipakai untuk memastikan model dan kode inti bekerja sebelum aplikasi dipasang."""
import sys
import mutu_beras as mb

info = mb.load_info()
classes = info.get('class_names', mb.DEFAULT_CLASSES)
model, mode = mb.load_model()
print('Model dimuat lewat:', mode, '| kelas:', classes)
for path in sys.argv[1:]:
    img = mb.load_photo(path)
    r = mb.predict(model, img, classes)
    p = ', '.join(f'{c}={v:.3f}' for c, v in zip(classes, r['prob']))
    print(f"{path}: HASIL={r['kelas']} | {p} | deteksi_ok={r['deteksi_ok']} | bagian_merah={r['red_fraction']:.2f} | suara_petak={r['suara_petak']}")
