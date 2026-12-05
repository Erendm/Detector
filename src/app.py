import os
import stat
import shutil
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from sklearn.preprocessing import MinMaxScaler
from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

st.set_page_config(
    page_title="Endüstriyel Kalite Kontrol & Aktif Öğrenme Sistemi",
    page_icon="🔍",
    layout="wide",
)

CATEGORIES = ["bottle", "metal_nut", "capsule"]
CLEAN_ROOT = os.path.join("data", "mvtec")
AL_ROOT = os.path.join("data", "mvtec_al")
RESULTS_DIR = "results"
APP_WORK_ROOT = os.path.join(tempfile.gettempdir(), "patchcore_web_ui")


def remove_readonly(func, path, exc_info):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def safe_rmtree(folder_path):
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path, onerror=remove_readonly)


def build_mvtec_workspace(category, extra_good_paths, test_mode="holdout", single_image_path=None):
    cat_dir = os.path.join(APP_WORK_ROOT, category)
    safe_rmtree(cat_dir)

    train_good_dst = os.path.join(cat_dir, "train", "good")
    os.makedirs(train_good_dst, exist_ok=True)

    orig_train_good = os.path.join(CLEAN_ROOT, category, "train", "good")
    for fname in os.listdir(orig_train_good):
        src = os.path.join(orig_train_good, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(train_good_dst, fname))

    for idx, src in enumerate(extra_good_paths):
        if os.path.exists(src):
            ext = os.path.splitext(src)[1]
            shutil.copy2(src, os.path.join(train_good_dst, f"operator_good_{idx:04d}{ext}"))

    test_dst = os.path.join(cat_dir, "test")
    if test_mode == "single" and single_image_path is not None:
        single_good_dir = os.path.join(test_dst, "good")
        os.makedirs(single_good_dir, exist_ok=True)
        shutil.copy2(single_image_path, os.path.join(single_good_dir, "query_image.png"))
        return cat_dir

    source_folder = "pool" if test_mode == "pool" else "test"
    test_src = os.path.join(AL_ROOT, category, source_folder)
    shutil.copytree(test_src, test_dst)

    gt_src = os.path.join(CLEAN_ROOT, category, "ground_truth")
    gt_dst = os.path.join(cat_dir, "ground_truth")
    if os.path.exists(gt_src):
        for defect_type in os.listdir(test_dst):
            if defect_type == "good":
                continue
            d_dir = os.path.join(test_dst, defect_type)
            if not os.path.isdir(d_dir):
                continue
            os.makedirs(os.path.join(gt_dst, defect_type), exist_ok=True)
            for fname in os.listdir(d_dir):
                stem = os.path.splitext(fname)[0]
                mask_name = f"{stem}_mask.png"
                src_mask = os.path.join(gt_src, defect_type, mask_name)
                if os.path.exists(src_mask):
                    shutil.copy2(src_mask, os.path.join(gt_dst, defect_type, mask_name))

    return cat_dir


def fit_and_eval_model(category, extra_good_paths):
    build_mvtec_workspace(category, extra_good_paths, test_mode="holdout")
    dm = MVTecAD(
        root=APP_WORK_ROOT,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,
    )
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.1,
    )
    engine = Engine(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=os.path.join(RESULTS_DIR, "ui_logs"),
        logger=False,
    )
    engine.fit(model=model, datamodule=dm)
    metrics = engine.test(model=model, datamodule=dm, verbose=False)[0]
    img_auroc = round(metrics.get("image_AUROC", 0.0) * 100, 2)
    pix_auroc = round(metrics.get("pixel_AUROC", 0.0) * 100, 2)

    build_mvtec_workspace(category, extra_good_paths, test_mode="pool")
    pool_dm = MVTecAD(
        root=APP_WORK_ROOT,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,
    )
    preds = engine.predict(model=model, datamodule=pool_dm)
    records = []
    for batch in preds:
        paths = batch.image_path if hasattr(batch, "image_path") else batch["image_path"]
        scores = batch.pred_score if hasattr(batch, "pred_score") else batch["pred_score"]
        for p, s in zip(paths, scores.detach().cpu().numpy().tolist()):
            parent = os.path.basename(os.path.dirname(p))
            orig_p = os.path.join(AL_ROOT, category, "pool", parent, os.path.basename(p))
            records.append({
                "path": orig_p,
                "true_label": "Sağlam" if parent == "good" else f"Kusurlu ({parent})",
                "raw_score": float(s),
            })

    df_pool = pd.DataFrame(records)
    scaler = MinMaxScaler()
    df_pool["norm_score"] = scaler.fit_transform(df_pool[["raw_score"]])
    df_pool["uncertainty"] = 1.0 - np.abs(df_pool["norm_score"] - 0.5) * 2.0
    threshold = float(df_pool["raw_score"].median())

    return model, img_auroc, pix_auroc, df_pool.sort_values("uncertainty", ascending=False), threshold


def predict_single_image(category, model, img_path):
    build_mvtec_workspace(category, [], test_mode="single", single_image_path=img_path)
    dm = MVTecAD(
        root=APP_WORK_ROOT,
        category=category,
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=0,
    )
    engine = Engine(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=os.path.join(RESULTS_DIR, "ui_logs"),
        logger=False,
    )
    preds = engine.predict(model=model, datamodule=dm)
    batch = preds[0]
    score = float(batch.pred_score[0].detach().cpu().item())

    orig_bgr = cv2.imread(img_path)
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    h, w = orig_rgb.shape[:2]

    amap = None
    if hasattr(batch, "anomaly_map") and batch.anomaly_map is not None:
        amap = batch.anomaly_map[0].squeeze().detach().cpu().numpy()
    elif isinstance(batch, dict) and batch.get("anomaly_map") is not None:
        amap = batch["anomaly_map"][0].squeeze().detach().cpu().numpy()

    if amap is not None:
        amap_resized = cv2.resize(amap, (w, h))
        amap_norm = cv2.normalize(amap_resized, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(amap_norm, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig_rgb, 0.55, heatmap_rgb, 0.45, 0)
    else:
        overlay = orig_rgb

    return score, orig_rgb, overlay


# --- Oturum Durumu (Session State) ---
if "models_cache" not in st.session_state:
    st.session_state.models_cache = {}
if "added_normals" not in st.session_state:
    st.session_state.added_normals = {c: [] for c in CATEGORIES}
if "reviewed_paths" not in st.session_state:
    st.session_state.reviewed_paths = {c: set() for c in CATEGORIES}

# --- Yan Menü (Sidebar) ---
st.sidebar.title("🏭 Kalite Kontrol Paneli")
selected_cat = st.sidebar.selectbox("Ürün Kategorisi Seçin", CATEGORIES, index=2)
device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
st.sidebar.info(f"**Donanım:** {device_name}\n\n**Model:** PatchCore (WideResNet-50-2)")

if st.sidebar.button("🔄 Modeli Yükle / Bellek Bankasını Güncelle", use_container_width=True):
    with st.spinner(f"'{selected_cat}' için PatchCore bellek bankası hazırlanıyor..."):
        st.session_state.models_cache[selected_cat] = fit_and_eval_model(
            selected_cat, st.session_state.added_normals[selected_cat]
        )

if selected_cat not in st.session_state.models_cache:
    with st.spinner(f"'{selected_cat}' başlangıç modeli GPU üzerinde hazırlanıyor..."):
        st.session_state.models_cache[selected_cat] = fit_and_eval_model(
            selected_cat, st.session_state.added_normals[selected_cat]
        )

model, cur_img_auroc, cur_pix_auroc, df_pool, score_threshold = st.session_state.models_cache[selected_cat]

st.sidebar.markdown("---")
st.sidebar.metric("Nihai Test Image AUROC", f"%{cur_img_auroc}")
st.sidebar.metric("Nihai Test Pixel AUROC", f"%{cur_pix_auroc}")
st.sidebar.metric("Operatör Onaylı Yeni Sağlam Örnek", len(st.session_state.added_normals[selected_cat]))

# --- Ana Başlık ---
st.title("🔍 Aktif Öğrenme Tabanlı Endüstriyel Görsel Kalite Kontrol")
st.caption("Mersin Üniversitesi Bilgisayar Mühendisliği Bitirme Projesi — Cemal Eren Demir")

tab1, tab2, tab3 = st.tabs([
    "1️⃣ Canlı Ürün Testi & Isı Haritası",
    "2️⃣ Aktif Öğrenme Operatör Ekranı",
    "3️⃣ Deney Raporları & Öğrenme Eğrileri",
])

# === SEKME 1: CANLI TEST ===
with tab1:
    st.subheader(f"Canlı Kusur Tespiti — Kategori: `{selected_cat}`")
    col_input, col_sample = st.columns([2, 1])

    with col_input:
        uploaded_file = st.file_uploader("Üretim hattından ürün fotoğrafı yükleyin (.png, .jpg)", type=["png", "jpg", "jpeg"])

    with col_sample:
        sample_type = st.selectbox("Veya Test Setinden Hazır Örnek Seçin", ["Seçiniz...", "Sağlam Örnek (good)", "Kusurlu Örnek (defect)"])

    target_image_path = None
    if uploaded_file is not None:
        tmp_upload = os.path.join(tempfile.gettempdir(), "uploaded_query.png")
        Image.open(uploaded_file).convert("RGB").save(tmp_upload)
        target_image_path = tmp_upload
    elif sample_type != "Seçiniz...":
        test_cat_dir = os.path.join(AL_ROOT, selected_cat, "test")
        if sample_type == "Sağlam Örnek (good)":
            g_dir = os.path.join(test_cat_dir, "good")
            files = sorted(os.listdir(g_dir))
            if files:
                target_image_path = os.path.join(g_dir, files[0])
        else:
            defect_folders = [d for d in sorted(os.listdir(test_cat_dir)) if d != "good"]
            if defect_folders:
                d_dir = os.path.join(test_cat_dir, defect_folders[0])
                files = sorted(os.listdir(d_dir))
                if files:
                    target_image_path = os.path.join(d_dir, files[0])

    if target_image_path is not None:
        with st.spinner("Görüntü analiz ediliyor ve kusur ısı haritası çıkarılıyor..."):
            pred_score, orig_rgb, overlay_rgb = predict_single_image(selected_cat, model, target_image_path)

        is_defective = pred_score > score_threshold
        c1, c2, c3 = st.columns(3)
        c1.metric("Anomali Skoru", f"{pred_score:.3f}")
        c2.metric("Karar Eşiği", f"{score_threshold:.3f}")
        if is_defective:
            c3.error("🚨 DURUM: KUSURLU ÜRÜN")
        else:
            c3.success("✅ DURUM: SAĞLAM ÜRÜN")

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(orig_rgb, caption="Orijinal Ürün Görüntüsü", use_container_width=True)
        with img_col2:
            st.image(overlay_rgb, caption="PatchCore Kusur Isı Haritası (Heatmap)", use_container_width=True)

# === SEKME 2: AKTİF ÖĞRENME OPERATÖR EKRANI ===
with tab2:
    st.subheader("İnsan-Döngüde (Human-in-the-Loop) Belirsizlik Örneklemesi")
    st.write(
        "Modelin ışık ve açı değişimleri nedeniyle karar sınırında en çok tereddüt ettiği görüntüler aşağıda listelenir. "
        "Operatör olarak **Sağlam** onayı verdiğiniz görüntüler bellek bankasına eklenir."
    )

    unreviewed_df = df_pool[~df_pool["path"].isin(st.session_state.reviewed_paths[selected_cat])].head(4)

    if unreviewed_df.empty:
        st.success("Bu kategorideki tüm belirsiz havuz görüntüleri operatör tarafından incelendi!")
    else:
        cols = st.columns(len(unreviewed_df))
        for idx, (_, row) in enumerate(unreviewed_df.iterrows()):
            with cols[idx]:
                st.image(row["path"], use_container_width=True)
                st.caption(f"Belirsizlik: **%{row['uncertainty']*100:.1f}** | Skor: `{row['raw_score']:.2f}`")
                if st.button("✅ Sağlam (Hafızaya Ekle)", key=f"ok_{selected_cat}_{idx}", use_container_width=True):
                    st.session_state.added_normals[selected_cat].append(row["path"])
                    st.session_state.reviewed_paths[selected_cat].add(row["path"])
                    st.rerun()
                if st.button("❌ Kusurlu (Reddet)", key=f"no_{selected_cat}_{idx}", use_container_width=True):
                    st.session_state.reviewed_paths[selected_cat].add(row["path"])
                    st.rerun()

    st.info(
        "💡 Yeni **Sağlam** örnekler işaretledikten sonra sol menüdeki **'Modeli Yükle / Bellek Bankasını Güncelle'** "
        "butonuna basarak Nihai Test AUROC artışını canlı gözlemleyebilirsiniz."
    )

# === SEKME 3: DENEY RAPORLARI ===
with tab3:
    st.subheader("1. Ay ve 2. Ay Deneysel Performans Karşılaştırması")
    curve_path = os.path.join(RESULTS_DIR, "month2_learning_curves.png")
    if os.path.exists(curve_path):
        st.image(curve_path, caption="Aktif Öğrenme Performans İyileşme Eğrileri", use_container_width=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**1. Ay: Temiz vs. Değişken Ortam Sonuçları**")
        m1_csv = os.path.join(RESULTS_DIR, "month1_baseline_results.csv")
        if os.path.exists(m1_csv):
            st.dataframe(pd.read_csv(m1_csv), use_container_width=True)
    with col_m2:
        st.markdown("**2. Ay: Aktif Öğrenme Bütçe Deneyleri**")
        m2_csv = os.path.join(RESULTS_DIR, "month2_active_learning_results.csv")
        if os.path.exists(m2_csv):
            st.dataframe(pd.read_csv(m2_csv), use_container_width=True)