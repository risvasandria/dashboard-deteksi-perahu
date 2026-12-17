"""
Dashboard Penelitian: Deteksi & Tracking Perahu
YOLO11n + ByteTrack vs BoT-SORT  (3 video, evaluasi TrackEval)

Jalankan:  streamlit run app.py
"""
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import cv2
import streamlit as st
import yaml
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ konfigurasi
BASE = Path(__file__).parent
DATA = BASE / "data"
# Opsional: letakkan video hasil tracking (mp4) di sini agar bisa diputar di dashboard
VIDEO_DIR = BASE / "videos"
MODEL_PATH = BASE / "models" / "best.pt"          # bobot YOLO11n hasil training Anda
TRACKER_YAML = {"ByteTrack": BASE / "models" / "bytetrack.yaml",
                "BoT-SORT": BASE / "models" / "botsort.yaml"}

st.set_page_config(page_title="Dashboard Tracking Perahu", page_icon="🚤", layout="wide")

TRACKERS = ["ByteTrack", "BoT-SORT"]
COLOR = {"ByteTrack": "#1f77b4", "BoT-SORT": "#ff7f0e"}
VIDEOS = ["Video_1", "Video_2", "Video_3"]
VIDEO_FILE = {"Video_1": "Perahu_1.mp4", "Video_2": "Perahu_2.mp4", "Video_3": "Perahu_3.mp4"}
VIDEO_FRAMEPREFIX = {"Video_1": "video000", "Video_2": "video001", "Video_3": "video002"}
METRICS = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1", "Precision", "Recall"]
METRIC_INFO = {
    "HOTA": "Skor gabungan deteksi + asosiasi (makin tinggi makin baik).",
    "DetA": "Akurasi deteksi: seberapa baik objek ditemukan.",
    "AssA": "Akurasi asosiasi: seberapa konsisten ID dijaga antar-frame.",
    "LocA": "Akurasi lokalisasi: ketepatan posisi kotak terhadap ground truth.",
    "MOTA": "Akurasi multi-objek; bisa NEGATIF jika false positive + miss + ID switch melebihi jumlah objek.",
    "IDF1": "Kualitas identitas: F1 dari pencocokan ID jangka panjang.",
    "Precision": "Porsi prediksi yang benar.",
    "Recall": "Porsi objek ground truth yang berhasil ditemukan.",
    "FPS": "Kecepatan pemrosesan tracker (frame per detik).",
}


# ------------------------------------------------------------------ loader
@st.cache_data
def csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(DATA / "rekap" / name, **kw)


@st.cache_data
def tracking(tracker: str, video: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "tracking" / f"{tracker.lower().replace('-', '')}_{video}_tracking.csv")
    df["cx"] = (df.x1 + df.x2) / 2
    df["cy"] = (df.y1 + df.y2) / 2
    return df


@st.cache_data
def ground_truth(video: str) -> pd.DataFrame:
    g = pd.read_csv(DATA / "gt" / f"{video}.txt", header=None).iloc[:, :6]
    g.columns = ["frame", "track_id", "x", "y", "w", "h"]
    g["x1"], g["y1"], g["x2"], g["y2"] = g.x, g.y, g.x + g.w, g.y + g.h
    return g


@st.cache_data
def trackeval_summary(tracker: str) -> pd.Series:
    lines = (DATA / "rekap" / f"trackeval_{tracker}.txt").read_text().strip().splitlines()
    return pd.Series(dict(zip(lines[0].split(), map(float, lines[1].split()))))


@st.cache_data
def tracker_cfg(name: str) -> dict:
    return yaml.safe_load((DATA / name).read_text())


def img(path: Path, caption: str = ""):
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Gambar tidak ditemukan: {path.name}")


def fig_style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig



# ------------------------------------------------------------------ inferensi
def new_model():
    """Model baru tiap proses video agar state tracker (ID) mulai dari nol."""
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


def detect_image(pil_img, conf, iou, imgsz):
    res = new_model().predict(np.array(pil_img.convert("RGB"))[:, :, ::-1], conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    out = Image.fromarray(res.plot()[:, :, ::-1])
    rows = [dict(confidence=float(c), x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3]))
            for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
    return out, pd.DataFrame(rows, columns=["confidence", "x1", "y1", "x2", "y2"])


def to_h264(src: str, dst: str) -> bool:
    """Konversi mp4v -> H.264 agar bisa diputar di browser."""
    try:
        import imageio_ffmpeg
        r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src, "-vcodec", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-loglevel", "error", dst])
        return r.returncode == 0
    except Exception:
        return False


def process_video(path, tracker, conf, iou, imgsz, stride, max_frames, progress=None):
    model = new_model()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = tempfile.mkdtemp()
    raw, final = f"{tmp}/raw.mp4", f"{tmp}/hasil.mp4"
    wr = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
    rows, per_frame, n_read, n_done, t0 = [], [], 0, 0, time.time()
    target = min(total, max_frames * stride)
    while n_done < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        n_read += 1
        if (n_read - 1) % stride:
            continue
        r = model.track(frame, persist=True, tracker=str(TRACKER_YAML[tracker]), conf=conf, iou=iou,
                        imgsz=imgsz, verbose=False)[0]
        wr.write(r.plot())
        n_done += 1
        if r.boxes is not None and len(r.boxes):
            xyxy, cf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else [-1] * len(cf)
            for i, b, c in zip(ids, xyxy, cf):
                rows.append(dict(frame=n_read, track_id=int(i), confidence=float(c),
                                 x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])))
        per_frame.append(dict(frame=n_read, jumlah=0 if r.boxes is None else len(r.boxes)))
        if progress:
            progress(min(n_read / max(target, 1), 1.0), f"Memproses frame {n_read}/{target}")
    cap.release(); wr.release()
    elapsed = time.time() - t0
    ok = to_h264(raw, final)
    data = Path(final if ok else raw).read_bytes()
    return dict(video=data, h264=ok, tracks=pd.DataFrame(rows, columns=["frame", "track_id", "confidence", "x1", "y1", "x2", "y2"]),
                per_frame=pd.DataFrame(per_frame), fps_proc=n_done / max(elapsed, 1e-6), n_frames=n_done,
                tracker=tracker, size=(w, h))

# ------------------------------------------------------------------ data inti
rekap = csv("rekap_akhir_9_metrik.csv").set_index("Tracker")
per_video = csv("hasil_trackeval_per_video.csv")
fps_detail = csv("detail_fps.csv")
vinfo = csv("informasi_video.csv")

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🚤 Tracking Perahu")
st.sidebar.caption("YOLO11n + ByteTrack vs BoT-SORT")
PAGES = [
    "🔍 Deteksi & Tracking",
    "📊 Ringkasan",
    "🎯 Dataset & Deteksi YOLO11n",
    "⚖️ Perbandingan Tracker",
    "🛰️ Analisis Tracking per Video",
    "🖼️ Frame Explorer",
    "🧮 Kalman & Hungarian",
    "🎞️ Galeri & Video",
    "📝 Catatan Data",
]
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption(
    "Sumber: TrackEval (HOTA, DetA, AssA, LocA, MOTA, IDF1, Precision, Recall) "
    "dan pengukuran FPS pada 3 video."
)

# =================================================================== DETEKSI & TRACKING
if page == PAGES[0]:
    st.title("🔍 Deteksi & Tracking Perahu")
    st.caption("Unggah gambar atau video untuk melacak perahu .")
    if not MODEL_PATH.exists():
        st.error(f"File model tidak ditemukan: `{MODEL_PATH}`. Letakkan `best.pt` di folder `models/`.")
        st.stop()
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        st.error("Library `ultralytics` belum terpasang. Jalankan: `pip install -r requirements.txt`")
        st.stop()

    with st.sidebar.expander("⚙️ Pengaturan deteksi", expanded=True):
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                         help="Naikkan untuk mengurangi false positive; turunkan agar perahu kecil lebih mudah terdeteksi.")
        iou_nms = st.slider("IoU NMS", 0.1, 0.9, 0.7, 0.05)
        imgsz = st.select_slider("Ukuran input (imgsz)", [320, 480, 640, 800, 960, 1280], value=640,
                                 help="Lebih besar = perahu kecil lebih terlihat, tetapi lebih lambat.")

    tab_img, tab_vid = st.tabs(["🖼️ Gambar", "🎬 Video + Tracking"])

    with tab_img:
        src = st.radio("Sumber", ["Unggah file", "Kamera"], horizontal=True)
        f = st.file_uploader("Gambar (JPG/PNG)", type=["jpg", "jpeg", "png"]) if src == "Unggah file" \
            else st.camera_input("Ambil foto")
        if f is not None:
            im = Image.open(f)
            with st.spinner("Mendeteksi..."):
                out, det = detect_image(im, conf, iou_nms, imgsz)
            a, b = st.columns(2)
            a.image(im, caption="Asli", width="stretch")
            b.image(out, caption=f"Hasil deteksi · {len(det)} perahu", width="stretch")
            st.metric("Jumlah perahu terdeteksi", len(det))
            if len(det):
                st.dataframe(det.style.format("{:.2f}"), width="stretch")
            import io
            buf = io.BytesIO(); out.save(buf, format="PNG")
            st.download_button("⬇️ Unduh gambar hasil", buf.getvalue(), "hasil_deteksi.png", "image/png")

    with tab_vid:
        c = st.columns(3)
        trk = c[0].selectbox("Algoritma tracking", TRACKERS,
                             help="ByteTrack lebih cepat; BoT-SORT menambah kompensasi gerak kamera.")
        stride = c[1].number_input("Proses setiap N frame", 1, 10, 1,
                                   help="1 = semua frame (paling akurat untuk ID). Naikkan agar lebih cepat.")
        maxf = c[2].number_input("Maksimum frame diproses", 30, 5000, 300, 30,
                                 help="Batasi agar proses tidak terlalu lama (terutama di server online/CPU).")
        vf = st.file_uploader("Video (MP4/AVI/MOV/MKV)", type=["mp4", "avi", "mov", "mkv"])
        if vf is not None:
            suffix = Path(vf.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(vf.getbuffer()); vpath = tf.name
            if st.button("▶️ Mulai deteksi & tracking", type="primary"):
                bar = st.progress(0.0, text="Menyiapkan model...")
                st.session_state["det_result"] = process_video(
                    vpath, trk, conf, iou_nms, imgsz, int(stride), int(maxf),
                    progress=lambda p, t: bar.progress(p, text=t))
                bar.empty()

        R = st.session_state.get("det_result")
        if R:
            tr, pf = R["tracks"], R["per_frame"]
            st.success(f"Selesai · {R['n_frames']} frame · {R['tracker']} · {R['fps_proc']:.1f} FPS proses")
            k = st.columns(4)
            k[0].metric("ID perahu unik", tr.track_id.nunique() if len(tr) else 0)
            k[1].metric("Total deteksi", len(tr))
            k[2].metric("Rata-rata perahu/frame", f"{pf.jumlah.mean():.2f}" if len(pf) else "0")
            k[3].metric("Confidence rata-rata", f"{tr.confidence.mean():.2f}" if len(tr) else "-")
            st.video(R["video"])
            if not R["h264"]:
                st.warning("Konversi H.264 gagal; jika video tidak bisa diputar, unduh file-nya.")
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Unduh video hasil", R["video"], "hasil_tracking.mp4", "video/mp4")
            d2.download_button("⬇️ Unduh CSV tracking", tr.to_csv(index=False), "hasil_tracking.csv", "text/csv")
            if len(pf):
                st.plotly_chart(fig_style(px.line(pf, x="frame", y="jumlah", title="Jumlah perahu per frame"), 300),
                                width="stretch")
            if len(tr):
                life = tr.groupby("track_id").agg(frame_awal=("frame", "min"), frame_akhir=("frame", "max"),
                                                  jumlah_frame=("frame", "count"),
                                                  conf_rata2=("confidence", "mean")).reset_index()
                st.subheader("Daftar ID perahu")
                st.dataframe(life.style.format({"conf_rata2": "{:.2f}"}), hide_index=True, width="stretch")

# =================================================================== RINGKASAN
elif page == PAGES[1]:
    st.title("📊 Ringkasan Penelitian")
    st.write(
        "Penelitian ini membandingkan dua algoritma pelacakan, **ByteTrack** dan **BoT-SORT**, "
        "dengan detektor **YOLO11n** (1 kelas: *perahu*) pada tiga video. "
        "Angka di bawah adalah hasil **gabungan (combined) TrackEval** untuk ketiga video."
    )

    cols = st.columns(4)
    for col, m, fmt in zip(cols, ["HOTA", "IDF1", "MOTA", "FPS"], ["{:.2f}", "{:.2f}", "{:.2f}", "{:.1f}"]):
        a, b = rekap.loc["ByteTrack", m], rekap.loc["BoT-SORT", m]
        col.metric(f"{m} · ByteTrack", fmt.format(a), f"{a - b:+.2f} vs BoT-SORT", help=METRIC_INFO[m])
    cols = st.columns(4)
    for col, m in zip(cols, ["Precision", "Recall", "DetA", "AssA"]):
        a, b = rekap.loc["ByteTrack", m], rekap.loc["BoT-SORT", m]
        col.metric(f"{m} · ByteTrack", f"{a:.2f}", f"{a - b:+.2f} vs BoT-SORT", help=METRIC_INFO[m])

    fps_gain = rekap.loc["ByteTrack", "FPS"] / rekap.loc["BoT-SORT", "FPS"] - 1
    max_gap = (rekap.loc["ByteTrack", METRICS] - rekap.loc["BoT-SORT", METRICS]).abs().max()
    st.info(
        f"**Temuan utama:** selisih kualitas tracking kedua metode sangat kecil "
        f"(selisih terbesar pada 8 metrik akurasi hanya **{max_gap:.2f} poin**), "
        f"sedangkan **ByteTrack {fps_gain:.0%} lebih cepat** "
        f"({rekap.loc['ByteTrack','FPS']:.1f} vs {rekap.loc['BoT-SORT','FPS']:.1f} FPS)."
    )

    long = rekap.reset_index().melt("Tracker", METRICS, var_name="Metrik", value_name="Nilai")
    fig = px.bar(long, x="Metrik", y="Nilai", color="Tracker", barmode="group",
                 color_discrete_map=COLOR, text_auto=".1f", title="Perbandingan 8 metrik akurasi (combined)")
    st.plotly_chart(fig_style(fig, 420), width="stretch")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Tabel rekap akhir")
        st.dataframe(rekap.style.format("{:.2f}").background_gradient(axis=0, cmap="Blues"),
                     width="stretch")
    with c2:
        st.subheader("Performa antar-video")
        met = st.selectbox("Metrik", METRICS, index=0, key="ring_met")
        fig = px.bar(per_video, x="Video", y=met, color="Tracker", barmode="group",
                     color_discrete_map=COLOR, text_auto=".1f")
        st.plotly_chart(fig_style(fig, 300), width="stretch")

# =================================================================== DETEKSI
elif page == PAGES[2]:
    st.title("🎯 Dataset & Deteksi YOLO11n")
    det = csv("metrik_deteksi.csv").iloc[0]
    res = csv("results.csv")
    res.columns = [c.strip() for c in res.columns]
    manifest = csv("manifest_frames.csv")

    c = st.columns(4)
    c[0].metric("Precision", f"{det['Precision']:.3f}")
    c[1].metric("Recall", f"{det['Recall']:.3f}")
    c[2].metric("mAP@50", f"{det['mAP50']:.3f}")
    c[3].metric("mAP@50-95", f"{det['mAP50-95']:.3f}")

    t1, t2, t3 = st.tabs(["Dataset", "Kurva Training", "Evaluasi Deteksi"])
    with t1:
        a, b = st.columns(2)
        with a:
            st.subheader("Informasi video")
            st.dataframe(vinfo.rename(columns={"video_id": "ID", "duration_sec": "durasi (detik)"}),
                         hide_index=True, width="stretch")
        with b:
            st.subheader("Pembagian frame (manifest)")
            sp = manifest.groupby(["video_name", "split"]).size().reset_index(name="jumlah")
            fig = px.bar(sp, x="video_name", y="jumlah", color="split", text="jumlah",
                         labels={"video_name": "Video"})
            st.plotly_chart(fig_style(fig, 300), width="stretch")
        st.caption(f"Total {len(manifest)} frame sampel · Kelas: 1 (perahu) · "
                   f"Split: train / val / test dipisah per video.")
    with t2:
        best = res.loc[res["metrics/mAP50-95(B)"].idxmax()]
        st.write(f"Training berhenti di epoch **{int(res.epoch.max())}** (patience=20, maks 100). "
                 f"mAP50-95 terbaik di epoch **{int(best.epoch)}** = {best['metrics/mAP50-95(B)']:.3f}.")
        a, b = st.columns(2)
        loss = res.melt("epoch", ["train/box_loss", "train/cls_loss", "train/dfl_loss",
                                  "val/box_loss", "val/cls_loss", "val/dfl_loss"], "Loss", "Nilai")
        a.plotly_chart(fig_style(px.line(loss, x="epoch", y="Nilai", color="Loss", title="Loss training & validasi")),
                       width="stretch")
        mt = res.melt("epoch", ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
                                "metrics/mAP50-95(B)"], "Metrik", "Nilai")
        mt["Metrik"] = mt["Metrik"].str.replace("metrics/", "").str.replace("(B)", "", regex=False)
        b.plotly_chart(fig_style(px.line(mt, x="epoch", y="Nilai", color="Metrik", title="Metrik validasi per epoch")),
                       width="stretch")
    with t3:
        g = DATA / "gambar" / "yolo"
        a, b = st.columns(2)
        with a: img(g / "BoxPR_curve.png", "Kurva Precision-Recall")
        with b: img(g / "BoxF1_curve.png", "Kurva F1")
        a, b = st.columns(2)
        with a: img(g / "confusion_matrix.png", "Confusion matrix")
        with b: img(g / "confusion_matrix_normalized.png", "Confusion matrix (normalisasi)")
        a, b = st.columns(2)
        with a: img(g / "val_batch0_labels.jpg", "Validasi: label (ground truth)")
        with b: img(g / "val_batch0_pred.jpg", "Validasi: prediksi")

# =================================================================== PERBANDINGAN
elif page == PAGES[3]:
    st.title("⚖️ Perbandingan ByteTrack vs BoT-SORT")
    t1, t2, t3, t4 = st.tabs(["Per metrik & video", "Kecepatan (FPS)", "Kesalahan & ID", "Konfigurasi"])

    with t1:
        sel = st.multiselect("Pilih metrik", METRICS, default=["HOTA", "IDF1", "MOTA"])
        if sel:
            d = per_video.melt(["Tracker", "Video"], sel, "Metrik", "Nilai")
            fig = px.bar(d, x="Video", y="Nilai", color="Tracker", facet_col="Metrik", barmode="group",
                         color_discrete_map=COLOR, text_auto=".1f")
            fig.update_yaxes(matches=None, showticklabels=True)
            st.plotly_chart(fig_style(fig, 400), width="stretch")

        st.subheader("Radar (combined)")
        rad = go.Figure()
        for t in TRACKERS:
            vals = [max(rekap.loc[t, m], 0) for m in METRICS]
            rad.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=METRICS + METRICS[:1], name=t,
                                          line_color=COLOR[t], fill="toself", opacity=0.5))
        rad.update_layout(polar=dict(radialaxis=dict(range=[0, 80])))
        st.plotly_chart(fig_style(rad, 420), width="stretch")
        st.caption("MOTA negatif ditampilkan sebagai 0 pada radar (lihat angka aslinya di tabel).")
        st.subheader("Tabel per video")
        st.dataframe(per_video.set_index(["Tracker", "Video"]).style.format("{:.2f}"), width="stretch")

    with t2:
        a, b = st.columns(2)
        fig = px.bar(fps_detail, x="video", y="fps", color="tracker", barmode="group",
                     color_discrete_map=COLOR, text_auto=".1f", title="FPS per video")
        fig.add_hline(y=float(vinfo.fps.mean()), line_dash="dash",
                      annotation_text=f"FPS video sumber ≈ {vinfo.fps.mean():.0f}")
        a.plotly_chart(fig_style(fig), width="stretch")
        sc = rekap.reset_index()
        fig = px.scatter(sc, x="FPS", y="HOTA", color="Tracker", color_discrete_map=COLOR, size=[30, 30],
                         text="Tracker", title="Trade-off kecepatan vs HOTA")
        fig.update_traces(textposition="top center")
        b.plotly_chart(fig_style(fig), width="stretch")
        st.dataframe(fps_detail[["tracker", "video", "total_frame", "waktu_proses", "fps"]]
                     .rename(columns={"waktu_proses": "waktu proses (detik)"}),
                     hide_index=True, width="stretch")
        st.caption("Keduanya mendekati/melebihi FPS video sumber (~60), tetapi ByteTrack lebih "
                   "mampu dijalankan real-time dengan margin lebih besar.")

    with t3:
        s = pd.DataFrame({t: trackeval_summary(t) for t in TRACKERS})
        rows = ["CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "Frag", "IDs", "GT_IDs", "MT", "PT", "ML"]
        names = {"CLR_TP": "True Positive", "CLR_FN": "False Negative (miss)", "CLR_FP": "False Positive",
                 "IDSW": "ID Switch", "Frag": "Fragmentasi", "IDs": "Jumlah ID prediksi",
                 "GT_IDs": "Jumlah ID ground truth", "MT": "Mostly Tracked", "PT": "Partially Tracked",
                 "ML": "Mostly Lost"}
        tab = s.loc[rows].rename(index=names)
        a, b = st.columns([2, 3])
        a.dataframe(tab.astype(int), width="stretch")
        err = s.loc[["CLR_TP", "CLR_FN", "CLR_FP"]].rename(index=names).reset_index() \
            .melt("index", var_name="Tracker", value_name="Jumlah")
        fig = px.bar(err, x="index", y="Jumlah", color="Tracker", barmode="group",
                     color_discrete_map=COLOR, text_auto=True, labels={"index": ""})
        b.plotly_chart(fig_style(fig, 330), width="stretch")
        st.warning(
            f"Ground truth hanya berisi **{int(s.loc['GT_IDs','ByteTrack'])} perahu**, namun tracker "
            f"menghasilkan **{int(s.loc['IDs','ByteTrack'])}** (ByteTrack) dan **{int(s.loc['IDs','BoT-SORT'])}** "
            f"(BoT-SORT) ID berbeda → identitas banyak terfragmentasi. Ini menjelaskan AssA/IDF1 yang rendah, "
            f"dan false positive yang besar membuat MOTA negatif."
        )

    with t4:
        a, b = st.columns(2)
        for col, (t, f) in zip((a, b), (("ByteTrack", "bytetrack.yaml"), ("BoT-SORT", "botsort.yaml"))):
            col.subheader(t)
            col.dataframe(pd.DataFrame(tracker_cfg(f).items(), columns=["Parameter", "Nilai"]).astype(str),
                          hide_index=True, width="stretch")
        st.caption("Parameter bersama identik (track_high/low_thresh, new_track_thresh, track_buffer, match_thresh). "
                   "BoT-SORT menambah kompensasi gerak kamera (GMC sparseOptFlow); ReID dimatikan.")

# =================================================================== ANALISIS TRACKING
elif page == PAGES[4]:
    st.title("🛰️ Analisis Tracking per Video")
    c = st.columns(3)
    trk = c[0].selectbox("Tracker", TRACKERS)
    vid = c[1].selectbox("Video", VIDEOS, index=2)
    df, gt = tracking(trk, vid), ground_truth(vid)

    life = df.groupby("track_id").agg(frame_awal=("frame", "min"), frame_akhir=("frame", "max"),
                                      durasi=("frame", "count"), conf_rata2=("confidence", "mean")).reset_index()
    k = st.columns(5)
    k[0].metric("Deteksi (baris)", f"{len(df):,}")
    k[1].metric("ID unik prediksi", df.track_id.nunique())
    k[2].metric("ID unik ground truth", gt.track_id.nunique())
    k[3].metric("Durasi track median", f"{int(life.durasi.median())} frame")
    k[4].metric("Confidence rata-rata", f"{df.confidence.mean():.2f}")

    t1, t2, t3 = st.tabs(["Jumlah objek", "Lintasan", "Track & confidence"])
    with t1:
        pc = df.groupby("frame").size().rename("Prediksi")
        gc = gt.groupby("frame").size().rename("Ground truth")
        cmp_ = pd.concat([pc, gc], axis=1).fillna(0).reset_index()
        win = st.slider("Rata-rata bergerak (frame)", 1, 300, 30)
        sm = cmp_.copy()
        sm[["Prediksi", "Ground truth"]] = sm[["Prediksi", "Ground truth"]].rolling(win, min_periods=1).mean()
        fig = px.line(sm, x="frame", y=["Prediksi", "Ground truth"],
                      title="Jumlah perahu per frame: prediksi vs ground truth",
                      color_discrete_map={"Prediksi": COLOR[trk], "Ground truth": "#2ca02c"})
        st.plotly_chart(fig_style(fig, 380), width="stretch")
        st.caption("Selisih garis menunjukkan miss (prediksi < GT) atau false positive (prediksi > GT).")
        tl = life.sort_values("frame_awal")
        fig = px.timeline(tl.assign(a=tl.frame_awal, b=tl.frame_akhir + 1), x_start="a", x_end="b",
                          y=tl.track_id.astype(str), title="Rentang hidup tiap ID (Gantt)")
        fig.layout.xaxis.type = "linear"
        fig.update_traces(width=0.8)
        fig.update_yaxes(title="track_id", autorange="reversed")
        st.plotly_chart(fig_style(fig, max(350, 14 * len(tl) + 120)), width="stretch")
    with t2:
        ids = sorted(df.track_id.unique())
        pick = st.multiselect("Filter ID (kosong = semua yang durasi ≥ 30 frame)", ids)
        d = df[df.track_id.isin(pick)] if pick else df[df.track_id.isin(life[life.durasi >= 30].track_id)]
        d = d.iloc[:: max(1, len(d) // 20000)]
        fig = px.scatter(d, x="cx", y="cy", color=d.track_id.astype(str), opacity=0.6,
                         title="Lintasan pusat kotak (piksel frame)")
        fig.update_traces(marker=dict(size=3))
        fig.update_yaxes(autorange="reversed", scaleanchor="x")
        fig.update_xaxes(range=[0, 832])
        st.plotly_chart(fig_style(fig, 480), width="stretch")
    with t3:
        a, b = st.columns(2)
        a.plotly_chart(fig_style(px.histogram(life, x="durasi", nbins=30,
                                              title="Distribusi durasi track (frame)")), width="stretch")
        b.plotly_chart(fig_style(px.histogram(df, x="confidence", nbins=40,
                                              title="Distribusi confidence")), width="stretch")
        st.dataframe(life.sort_values("durasi", ascending=False).style.format({"conf_rata2": "{:.2f}"}),
                     hide_index=True, width="stretch")

# =================================================================== FRAME EXPLORER
elif page == PAGES[5]:
    st.title("🖼️ Frame Explorer")
    st.caption("Tampilkan kotak tracking (dan ground truth) di atas frame sampel dari video.")
    c = st.columns([1, 1, 2])
    vid = c[0].selectbox("Video", VIDEOS)
    trk = c[1].selectbox("Tracker", TRACKERS)
    show_gt = c[2].checkbox("Tampilkan ground truth (hijau)", True)
    show_pred = c[2].checkbox("Tampilkan prediksi tracker (warna per ID)", True)

    pref = VIDEO_FRAMEPREFIX[vid]
    files = sorted((DATA / "frames").glob(f"{pref}_frame*.jpg"))
    if not files:
        st.warning("Tidak ada frame sampel untuk video ini.")
    else:
        idx = [int(f.stem.split("frame")[1]) for f in files]
        sel = st.select_slider("Frame sampel (indeks 0-based)", options=idx, value=idx[len(idx) // 2])
        fno = sel + 1  # file tracking/GT memakai nomor frame 1-based
        im = Image.open(DATA / "frames" / f"{pref}_frame{sel:08d}.jpg").convert("RGB")
        dr = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=14)
        except TypeError:
            font = ImageFont.load_default()
        palette = px.colors.qualitative.Bold
        npred = ngt = 0
        if show_gt:
            for r in ground_truth(vid).query("frame == @fno").itertuples():
                dr.rectangle([r.x1, r.y1, r.x2, r.y2], outline="#00e676", width=2)
                ngt += 1
        if show_pred:
            for r in tracking(trk, vid).query("frame == @fno").itertuples():
                col = palette[int(r.track_id) % len(palette)]
                dr.rectangle([r.x1, r.y1, r.x2, r.y2], outline=col, width=2)
                dr.text((r.x1, max(0, r.y1 - 16)), f"ID {int(r.track_id)} {r.confidence:.2f}", fill=col, font=font)
                npred += 1
        a, b = st.columns([3, 1])
        a.image(im, caption=f"{vid} · frame {sel} (nomor tracking {fno})", width="stretch")
        b.metric("Prediksi di frame ini", npred)
        b.metric("Ground truth di frame ini", ngt)
        b.caption("Jika GT = 0, anotasi mungkin belum dimulai pada frame tersebut "
                  "(mis. Video_1 baru beranotasi mulai frame 290).")

# =================================================================== KALMAN & HUNGARIAN
elif page == PAGES[6]:
    st.title("🧮 Kalman Filter & Hungarian Algorithm")
    st.caption("Analisis internal ByteTrack pada **Video_3** (1.848 frame).")
    kal, hun = csv("kalman_analysis.csv"), csv("hungarian_analysis.csv")
    t1, t2, t3 = st.tabs(["Kalman Filter", "Hungarian (asosiasi)", "Matriks ID"])
    with t1:
        c = st.columns(4)
        c[0].metric("Galat rata-rata", f"{kal.error_px.mean():.2f} px")
        c[1].metric("Galat median", f"{kal.error_px.median():.2f} px")
        c[2].metric("Persentil 95", f"{kal.error_px.quantile(.95):.2f} px")
        c[3].metric("Galat maksimum", f"{kal.error_px.max():.2f} px")
        a, b = st.columns(2)
        a.plotly_chart(fig_style(px.histogram(kal, x="error_px", nbins=60,
                                              title="Distribusi galat prediksi (px)")), width="stretch")
        per = kal.groupby("track_id").error_px.mean().reset_index()
        b.plotly_chart(fig_style(px.bar(per, x=per.track_id.astype(str), y="error_px",
                                        title="Galat rata-rata per track", labels={"x": "track_id"})),
                       width="stretch")
        tid = st.selectbox("Pilih track untuk detail", sorted(kal.track_id.unique()))
        d = kal[kal.track_id == tid]
        fig = go.Figure()
        fig.add_scatter(x=d.frame, y=d.observed_x, name="Observasi", mode="lines")
        fig.add_scatter(x=d.frame, y=d.predicted_x, name="Prediksi Kalman", mode="lines", line=dict(dash="dot"))
        fig.add_scatter(x=d.frame, y=d.corrected_x, name="Terkoreksi", mode="lines")
        fig.update_layout(title=f"Posisi X · track {tid}", xaxis_title="frame", yaxis_title="x (px)")
        st.plotly_chart(fig_style(fig, 380), width="stretch")
    with t2:
        c = st.columns(4)
        c[0].metric("Pasangan asosiasi", f"{len(hun):,}")
        c[1].metric("ID konsisten", f"{hun.id_consistent.mean():.2%}")
        c[2].metric("IoU rata-rata", f"{hun.iou.mean():.3f}")
        c[3].metric("Biaya rata-rata", f"{hun.cost.mean():.3f}")
        a, b = st.columns(2)
        a.plotly_chart(fig_style(px.histogram(hun, x="iou", nbins=50, title="Distribusi IoU pasangan")),
                       width="stretch")
        b.plotly_chart(fig_style(px.histogram(hun, x="cost", nbins=50, title="Distribusi biaya (1 − IoU)")),
                       width="stretch")
        bad = hun[~hun.id_consistent]
        st.subheader(f"Asosiasi dengan ID berubah ({len(bad)})")
        st.dataframe(bad, hide_index=True, width="stretch")
    with t3:
        m = csv("matriks_asosiasi_identitas.csv", index_col=0)
        fig = px.imshow(m.values, x=[str(c) for c in m.columns], y=[str(i) for i in m.index],
                        color_continuous_scale="Blues", aspect="auto", text_auto=True,
                        labels=dict(x="ID tracking ByteTrack", y="ID ground truth", color="Frame cocok"),
                        title="Matriks asosiasi identitas ByteTrack – Video_3")
        st.plotly_chart(fig_style(fig, 380), width="stretch")
        st.caption("Satu ID ground truth dilayani beberapa ID tracker (mis. GT 2 → ID 1 dan 18) "
                   "= bukti fragmentasi identitas.")

# =================================================================== GALERI & VIDEO
elif page == PAGES[7]:
    st.title("🎞️ Galeri Visualisasi & Video")
    t1, t2, t3 = st.tabs(["Hasil tracking", "Lintasan", "Video"])
    with t1:
        c = st.columns(2)
        v = c[0].selectbox("Video", VIDEOS, key="gv")
        t = c[1].selectbox("Tracker", TRACKERS, key="gt")
        img(DATA / "gambar" / "tracking" / f"{t.lower().replace('-', '')}_{v}.png", f"{t} · {v}")
    with t2:
        c = st.columns(2)
        v = c[0].selectbox("Video", VIDEOS, key="lv")
        t = c[1].selectbox("Tracker", TRACKERS, key="lt")
        img(DATA / "gambar" / "lintasan" / f"lintasan_{t.lower().replace('-', '')}_{v}.png", f"Lintasan {t} · {v}")
    with t3:
        st.write(f"Letakkan file video hasil tracking di folder `{VIDEO_DIR.name}/` "
                 f"(contoh: `Hasil_Tracking_ByteTrack_Video_3.mp4`). Video tidak disertakan karena ukurannya besar.")
        vids = sorted(VIDEO_DIR.glob("*.mp4")) if VIDEO_DIR.exists() else []
        if vids:
            st.video(str(st.selectbox("Pilih video", vids, format_func=lambda p: p.name)))
        else:
            st.info("Belum ada video di folder videos/.")

# =================================================================== CATATAN DATA
else:
    st.title("📝 Catatan Data & Interpretasi")
    st.markdown(
        """
**Sumber angka.** Seluruh metrik utama dari **TrackEval** (format MOT17) – dihitung *combined* pada 26.015
anotasi ground truth. Rata-rata aritmetika 3 video juga tersedia di file `rata_rata_aritmetika_3_video.csv`.

**Hal yang perlu diperhatikan saat menulis laporan:**
1. **Dua pipeline evaluasi menghasilkan angka berbeda.** Evaluasi awal (*py-motmetrics*, IoU 0,5) memberi
   MOTA Video_1 ≈ −39,3 %, sedangkan TrackEval ≈ −43,2 % (ByteTrack). Jumlah frame Video_1 pun berbeda
   (9.648 di motmetrics vs 9.937 total video). Pastikan satu sumber konsisten dipakai di bab hasil;
   dashboard ini memakai TrackEval.
2. **MOTA negatif** bukan error perhitungan: false positive + miss + ID switch melebihi jumlah objek GT
   (terutama Video_1 dan Video_2).
3. **Ground truth sangat sedikit ID** (7 perahu total) dibanding ID prediksi (≈94–99), sehingga fragmentasi
   identitas dominan; HOTA/IDF1 rendah terutama karena DetA & AssA rendah, bukan LocA (≈68 %).
4. **Video_2 sangat sulit** (Recall ≈ 5 %): hampir seluruh perahu tidak terdeteksi pada ambang konfigurasi saat ini.
5. **Video_1** baru memiliki anotasi mulai frame 290, sehingga deteksi sebelum frame itu terhitung false positive.
6. **Draf pembahasan lama** (`draf_pembahasan.txt`) hanya membahas ByteTrack dengan angka motmetrics –
   perlu diperbarui agar sesuai hasil akhir dua tracker.
7. Perbedaan HOTA ByteTrack vs BoT-SORT (~0,08 poin) **terlalu kecil untuk disimpulkan** sebagai superioritas;
   perbedaan yang bermakna hanya pada **FPS**.
        """
    )
    st.subheader("Glosarium metrik")
    st.dataframe(pd.DataFrame(METRIC_INFO.items(), columns=["Metrik", "Arti"]), hide_index=True,
                 width="stretch")
