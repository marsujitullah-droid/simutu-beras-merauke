# SiMUTU Beras Merauke

Prototipe klasifikasi mutu beras lokal Merauke (premium, medium, menir) dari foto ponsel.
Penelitian Unggulan Tingkat Fakultas (PUTF) 2026, Universitas Musamus.

- Model: MobileNetV2 (transfer learning dari ImageNet, fine-tuning ringan), dilatih dari 60 foto beras Merauke.
- Foto harus berupa gundukan beras di atas kertas merah polos. Foto di latar lain belum pernah diuji.
- Ini purwarupa penelitian, bukan alat sertifikasi mutu (SNI 6128:2020).

Menjalankan: `streamlit run app.py`. Berkas utama: `app.py`; logika inti: `mutu_beras.py`; model: folder `model/`.
