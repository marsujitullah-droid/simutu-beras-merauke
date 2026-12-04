"""SiMUTU Beras Merauke — prototipe klasifikasi mutu beras lokal Merauke dari foto (web Streamlit)."""
import hashlib
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

import mutu_beras as mb

st.set_page_config(page_title='SiMUTU Beras Merauke', page_icon='🌾', layout='wide')

WIT = timezone(timedelta(hours=9))       # Merauke: WIT (UTC+9)
AMBANG_YAKIN = 0.60                      # di bawah ini, hasil ditandai "kurang yakin"
AMBANG_MERAH = 0.15                      # bagian foto yang berwarna merah; di bawah ini diduga bukan di kertas merah
WARNA = {'premium': '#2e7d32', 'medium': '#d68910', 'menir': '#b03a2e'}


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner='Memuat model…')
def get_model():
    return mb.load_model()


@st.cache_data(show_spinner=False, max_entries=20)
def jalankan(_model, data: bytes, class_names: tuple):
    import io
    img = mb.load_photo(io.BytesIO(data))
    hasil = mb.predict(_model, img, list(class_names))
    hasil['overlay'] = mb.draw_overlay(img, hasil['kotak'], hasil['deteksi_ok'], hasil['koordinat'])
    hasil['ukuran'] = img.size
    return hasil


def lebar_penuh(fungsi, *args, **kw):
    """Tampilkan selebar kolom. API lebar berbeda antar versi Streamlit, jadi dicoba berurutan."""
    for opsi in ({'width': 'stretch'}, {'use_container_width': True}, {'use_column_width': True}, {}):
        try:
            return fungsi(*args, **kw, **opsi)
        except Exception:
            continue
    return fungsi(*args, **kw)


def nama(k):
    return mb.NAMA_TAMPIL.get(k, k.capitalize())


def bar(label, p, warna, tebal=False):
    w = f'{p * 100:.1f}'
    fw = '700' if tebal else '400'
    st.markdown(
        f"<div style='margin:6px 0'><div style='display:flex;justify-content:space-between;font-weight:{fw}'>"
        f"<span>{label}</span><span>{w}%</span></div>"
        f"<div style='background:#e8e8e8;border-radius:6px;height:14px'>"
        f"<div style='width:{w}%;background:{warna};height:14px;border-radius:6px'></div></div></div>",
        unsafe_allow_html=True)


# ------------------------------------------------------------------ sampul dan petunjuk
info = mb.load_info()
class_names = tuple(info.get('class_names', mb.DEFAULT_CLASSES))

st.title('SiMUTU Beras Merauke')
st.caption('Prototipe klasifikasi mutu beras lokal Merauke (premium, medium, menir) dari foto ponsel. '
           'Hasil penelitian Universitas Musamus, skema PUTF 2026.')

with st.sidebar:
    st.header('Cara memakai')
    st.markdown(
        '1. Letakkan segenggam beras sebagai **satu gundukan** di atas **kertas merah polos**.\n'
        '2. Foto dari atas, jarak sekitar 30–50 cm, dengan cahaya alami yang cukup.\n'
        '3. Unggah foto atau ambil foto lewat kamera, lalu baca hasilnya.')
    st.header('Batasan penting')
    st.markdown(
        '- Ini **purwarupa penelitian**, bukan alat sertifikasi mutu.\n'
        '- Model dilatih dari **60 foto** beras Merauke yang diberi label oleh petugas lokasi, '
        'jadi akurasinya belum diuji pada kamera, cahaya, dan varietas lain.\n'
        '- Foto **tanpa kertas merah** tidak pernah diuji dan hasilnya tidak dapat diandalkan.\n'
        '- Untuk keputusan penting, tetap gunakan penilaian petugas dan SNI 6128:2020.')
    if info:
        st.header('Tentang model')
        st.markdown(f"MobileNetV2 (transfer learning dari ImageNet, fine-tuning ringan). "
                    f"Dilatih {info.get('n_foto', '60')} foto / {info.get('n_petak', '480')} petak. "
                    f"Dibuat: {info.get('tanggal', '-')}.")

# ------------------------------------------------------------------ muat model
try:
    model, mode_muat = get_model()
except Exception as e:
    st.error('Model belum dapat dimuat. Pastikan folder `model/` berisi `model_mutu_beras.keras` '
             'dan/atau `model_mutu_beras.weights.h5` dari notebook pelatihan final.')
    st.exception(e)
    st.stop()

# ------------------------------------------------------------------ input foto
tab_unggah, tab_kamera = st.tabs(['Unggah foto', 'Ambil foto dengan kamera'])
with tab_unggah:
    f_unggah = st.file_uploader('Pilih foto beras (JPG atau PNG)', type=['jpg', 'jpeg', 'png'])
with tab_kamera:
    f_kamera = st.camera_input('Arahkan kamera ke gundukan beras di atas kertas merah')

sumber = f_unggah or f_kamera
if sumber is None:
    st.info('Unggah atau ambil foto beras di atas kertas merah untuk memulai.')

# ------------------------------------------------------------------ hasil
if 'riwayat' not in st.session_state:
    st.session_state.riwayat = []
    st.session_state.terakhir = None

if sumber is not None:
    data = sumber.getvalue()
    sidik = hashlib.md5(data).hexdigest()
    with st.spinner('Menganalisis foto…'):
        r = jalankan(model, data, class_names)

    kelas = r['kelas']
    p = dict(zip(class_names, r['prob']))
    pmax = float(r['prob'].max())
    peringatan = []
    if r['red_fraction'] < AMBANG_MERAH:
        peringatan.append('Foto tampaknya **tidak memakai kertas merah**. Model tidak pernah diuji pada latar lain, '
                          'jadi hasil di bawah tidak dapat diandalkan.')
    if not r['deteksi_ok']:
        peringatan.append('Gundukan beras **tidak terdeteksi** pada kertas merah, sehingga bagian tengah foto yang dipakai. '
                          'Coba foto ulang dengan gundukan beras lebih jelas di tengah kertas.')
    if pmax < AMBANG_YAKIN:
        peringatan.append(f'Model **kurang yakin** (probabilitas tertinggi {pmax * 100:.0f}%). '
                          'Perlakukan hasil ini sebagai dugaan, dan periksa dengan petugas.')

    kol_foto, kol_hasil = st.columns([1, 1], gap='large')
    with kol_foto:
        lebar_penuh(st.image, r['overlay'], caption='Kotak hijau: gundukan beras yang dianalisis (garis putih: 8 petak)')
    with kol_hasil:
        st.markdown(f"<div style='font-size:0.95rem;color:#666'>Perkiraan mutu</div>"
                    f"<div style='font-size:2.4rem;font-weight:700;color:{WARNA.get(kelas, '#333')}'>{nama(kelas)}</div>"
                    f"<div style='color:#666'>Probabilitas rata-rata 8 petak: {pmax * 100:.1f}%</div>",
                    unsafe_allow_html=True)
        st.write('')
        for k in sorted(class_names, key=lambda c: ['premium', 'medium', 'menir'].index(c) if c in ('premium', 'medium', 'menir') else 9):
            bar(nama(k), p[k], WARNA.get(k, '#555'), tebal=(k == kelas))
        for w in peringatan:
            st.warning(w)

    with st.expander('Lihat 8 petak yang dianalisis dan suara tiap petak'):
        cols = st.columns(4)
        for i, (pt, sv) in enumerate(zip(r['petak'], r['suara_petak'])):
            with cols[i % 4]:
                lebar_penuh(st.image, pt, caption=f'Petak {i + 1}: {nama(sv)}')
        tabel = pd.DataFrame(r['prob_per_petak'], columns=[nama(c) for c in class_names]).round(3)
        tabel.index = [f'Petak {i + 1}' for i in range(len(tabel))]
        lebar_penuh(st.dataframe, tabel)
        st.caption('Keputusan akhir = kelas dengan rata-rata probabilitas tertinggi dari 8 petak, '
                   'sama dengan protokol yang diuji pada penelitian.')

    # simpan ke riwayat sesi (sekali per foto)
    if st.session_state.terakhir != sidik:
        st.session_state.terakhir = sidik
        baris = {'waktu (WIT)': datetime.now(WIT).strftime('%Y-%m-%d %H:%M:%S'),
                 'berkas': getattr(sumber, 'name', 'kamera'),
                 'hasil': nama(kelas), 'probabilitas_tertinggi': round(pmax, 3)}
        for k in class_names:
            baris[f'p_{k}'] = round(float(p[k]), 3)
        baris['catatan'] = '; '.join(w.replace('**', '')[:60] for w in peringatan)
        st.session_state.riwayat.append(baris)

# ------------------------------------------------------------------ riwayat
if st.session_state.riwayat:
    st.divider()
    st.subheader('Riwayat klasifikasi (sesi ini)')
    rw = pd.DataFrame(st.session_state.riwayat)
    lebar_penuh(st.dataframe, rw, hide_index=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button('Unduh riwayat (CSV)', rw.to_csv(index=False).encode('utf-8'),
                           file_name='riwayat_klasifikasi_mutu_beras.csv', mime='text/csv')
    with c2:
        if st.button('Hapus riwayat'):
            st.session_state.riwayat = []
            st.session_state.terakhir = None
            st.rerun()
    st.caption('Riwayat hanya disimpan selama sesi browser ini dan hilang bila halaman ditutup. '
               'Aplikasi tidak menyimpan foto secara permanen.')

st.divider()
st.caption('Prototipe penelitian "Sistem Klasifikasi Mutu Beras Lokal Merauke Berbasis Citra Digital dan CNN" — '
           'Universitas Musamus. Bukan pengganti penilaian mutu resmi (SNI 6128:2020; Perbadan No. 2 Tahun 2023).')
