import os
import json
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "churn_model.joblib")
INFO_PATH = os.path.join(BASE_DIR, "model_info.json")
EVAL_PATH = os.path.join(BASE_DIR, "eval_summary.json")

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📡", layout="wide")

FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
NO_NET = "No internet service"
NO_PHONE = "No phone service"


# ------------------------------------------------------------------ muat model
@st.cache_resource
def load_model(path):
    return joblib.load(path)


if not os.path.exists(MODEL_PATH):
    st.error("Berkas model 'churn_model.joblib' tidak ditemukan di folder yang sama dengan app.py.")
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error("Model gagal dimuat. Biasanya karena versi scikit-learn berbeda dengan saat model disimpan.")
    st.exception(exc)
    st.stop()

info = {}
if os.path.exists(INFO_PATH):
    try:
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
    except Exception:
        info = {}

ev = {}
if os.path.exists(EVAL_PATH):
    try:
        with open(EVAL_PATH, "r", encoding="utf-8") as f:
            ev = json.load(f)
    except Exception:
        ev = {}

try:
    import sklearn
    saved_ver = info.get("sklearn_version")
    if saved_ver and saved_ver != sklearn.__version__:
        st.warning(
            f"Versi scikit-learn berbeda (model: {saved_ver}, aplikasi: {sklearn.__version__}). "
            "Hasil bisa tidak akurat; samakan versi di requirements.txt."
        )
except Exception:
    pass


# ------------------------------------------------------------------ fungsi bantu
def risk_label(p):
    if p >= 0.60:
        return "TINGGI"
    if p >= 0.40:
        return "SEDANG"
    return "RENDAH"


def service_select(label, internet_value, key):
    """Layanan tambahan: dikunci ke 'No internet service' bila pelanggan tanpa internet."""
    if internet_value == "No":
        st.selectbox(label, [NO_NET], disabled=True, key=key + "_locked")
        return NO_NET
    return st.selectbox(label, ["No", "Yes"], key=key + "_open")


def template_csv():
    rows = [
        ["Female", 0, "No", "No", 2, "Yes", "No", "Fiber optic", "No", "No", "No", "No", "No", "No",
         "Month-to-month", "Yes", "Electronic check", 80.0, 160.0],
        ["Male", 0, "Yes", "Yes", 60, "Yes", "Yes", "DSL", "Yes", "Yes", "Yes", "Yes", "No", "No",
         "Two year", "No", "Bank transfer (automatic)", 55.0, 3300.0],
        ["Female", 1, "No", "No", 15, "Yes", "No", "Fiber optic", "No", "Yes", "No", "No", "Yes", "Yes",
         "One year", "Yes", "Mailed check", 90.0, 1350.0],
    ]
    return pd.DataFrame(rows, columns=FEATURES).to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------ tampilan
st.title("📡 Sistem Peringatan Dini Churn Pelanggan")
st.caption(
    "Model: Random Forest + class weight. Skor bersifat indikatif untuk memprioritaskan "
    "tim retensi (bukan peluang pasti)."
)

tab1, tab2, tab_eval, tab3 = st.tabs(["Prediksi Individu", "Prediksi Batch (CSV)", "Evaluasi Model", "Tentang Model"])

# ================================================================== TAB 1
with tab1:
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Profil")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        partner = st.selectbox("Punya pasangan", ["Yes", "No"])
        dependents = st.selectbox("Punya tanggungan", ["Yes", "No"])
        tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 12)

    with c2:
        st.subheader("Layanan")
        phone = st.selectbox("Layanan telepon", ["Yes", "No"])
        if phone == "No":
            st.selectbox("Multiple lines", [NO_PHONE], disabled=True, key="ml_locked")
            multi = NO_PHONE
        else:
            multi = st.selectbox("Multiple lines", ["No", "Yes"], key="ml_open")
        internet = st.selectbox("Layanan internet", ["DSL", "Fiber optic", "No"])
        security = service_select("Online security", internet, "sec")
        backup = service_select("Online backup", internet, "bak")
        protect = service_select("Device protection", internet, "prot")

    with c3:
        st.subheader("Layanan lanjutan & tagihan")
        tech = service_select("Tech support", internet, "tech")
        tv = service_select("Streaming TV", internet, "tv")
        movies = service_select("Streaming movies", internet, "mov")
        contract = st.selectbox("Kontrak", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox(
            "Metode pembayaran",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly = st.number_input("Tagihan bulanan", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
        auto_total = st.checkbox("Hitung total tagihan otomatis (tenure x tagihan bulanan)", value=True)
        if auto_total:
            total = round(float(tenure) * float(monthly), 2)
            st.metric("Total tagihan (otomatis)", f"{total:,.2f}")
        else:
            total = st.number_input("Total tagihan", min_value=0.0, max_value=12000.0, value=0.0,
                                    step=1.0, key="total_manual")
            expected = float(tenure) * float(monthly)
            if tenure > 0 and abs(total - expected) > 0.3 * max(expected, 1.0):
                st.warning(
                    f"Total tagihan tampak tidak konsisten dengan tenure x tagihan bulanan "
                    f"(sekitar {expected:.0f}). Hasil bisa kurang akurat."
                )

    if st.button("Prediksi", type="primary"):
        row = pd.DataFrame(
            [[gender, senior, partner, dependents, tenure, phone, multi, internet,
              security, backup, protect, tech, tv, movies, contract, paperless,
              payment, monthly, total]],
            columns=FEATURES,
        )
        try:
            p = float(model.predict_proba(row)[0, 1])
        except Exception as exc:
            st.error("Prediksi gagal.")
            st.exception(exc)
            st.stop()

        lvl = risk_label(p)
        m1, m2 = st.columns(2)
        m1.metric("Skor risiko churn", f"{p * 100:.1f}%")
        m2.metric("Tingkat risiko", lvl)
        st.progress(min(max(p, 0.0), 1.0))

        if lvl == "TINGGI":
            st.error("Risiko TINGGI: prioritaskan intervensi retensi (promo, tawaran kontrak lebih panjang).")
        elif lvl == "SEDANG":
            st.warning("Risiko SEDANG: pantau dan pertimbangkan penawaran ringan.")
        else:
            st.success("Risiko RENDAH: tidak perlu intervensi khusus.")
        st.caption(
            "Catatan: model memakai class weight, sehingga skor cenderung lebih tinggi dari "
            "frekuensi churn sebenarnya. Gunakan sebagai peringkat risiko."
        )

# ================================================================== TAB 2
with tab2:
    st.write("Unggah CSV dengan kolom yang sama seperti dataset (customerID opsional).")
    st.download_button("Unduh contoh CSV (3 pelanggan)", template_csv(),
                       "contoh_pelanggan.csv", "text/csv", key="dl_template")
    up = st.file_uploader("File CSV", type="csv")
    if up is not None:
        try:
            data = pd.read_csv(up)
        except Exception as exc:
            st.error("CSV tidak bisa dibaca.")
            st.exception(exc)
            data = None
        if data is not None:
            missing = [c for c in FEATURES if c not in data.columns]
            if missing:
                st.error(f"Kolom berikut tidak ditemukan: {missing}")
            else:
                try:
                    X = data[FEATURES].copy()
                    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0)
                    proba = model.predict_proba(X)[:, 1]
                except Exception as exc:
                    st.error("Prediksi batch gagal. Periksa nilai kategori dan tipe data kolom.")
                    st.exception(exc)
                    proba = None
                if proba is not None:
                    out = data.copy()
                    out["Skor_Churn"] = proba.round(4)
                    out["Risiko"] = [risk_label(p) for p in proba]
                    hitung = out["Risiko"].value_counts()
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Risiko TINGGI", int(hitung.get("TINGGI", 0)))
                    k2.metric("Risiko SEDANG", int(hitung.get("SEDANG", 0)))
                    k3.metric("Risiko RENDAH", int(hitung.get("RENDAH", 0)))
                    st.dataframe(out.sort_values("Skor_Churn", ascending=False))
                    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                                       "hasil_prediksi_churn.csv", "text/csv", key="dl_result")

# ================================================================== TAB EVALUASI
def fmt(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return "-"


with tab_eval:
    st.subheader("Evaluasi model pada data uji hold-out (20%)")
    if not ev:
        st.info("Berkas eval_summary.json belum tersedia di repositori. Hasil evaluasi lengkap ada di notebook.")
    else:
        t = ev.get("test", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("CV F1 churn (mean ± std)", f"{fmt(ev.get('cv_f1_mean'))} ± {fmt(ev.get('cv_f1_std'))}")
        m2.metric("Test Recall (churn)", fmt(t.get("recall")))
        m3.metric("Test Precision (churn)", fmt(t.get("precision")))
        m4.metric("Test ROC-AUC", fmt(t.get("roc_auc")))

        cm = ev.get("confusion")
        if cm:
            st.markdown("**Confusion matrix (data uji)**")
            cm_df = pd.DataFrame(
                [[cm.get("tn"), cm.get("fp")], [cm.get("fn"), cm.get("tp")]],
                index=["Aktual: Tidak churn", "Aktual: Churn"],
                columns=["Prediksi: Tidak churn", "Prediksi: Churn"],
            )
            st.dataframe(cm_df)
            st.caption(
                f"Pelanggan churn yang lolos (False Negative): {cm.get('fn')} | "
                f"pelanggan setia yang salah ditandai (False Positive): {cm.get('fp')}."
            )

        rep = ev.get("classification_report")
        if rep:
            try:
                st.markdown("**Classification report**")
                st.dataframe(pd.DataFrame(rep).T.round(3))
            except Exception:
                pass

        sc = ev.get("scenarios")
        if sc:
            try:
                st.markdown("**Perbandingan skenario (data uji)**")
                st.dataframe(pd.DataFrame(sc))
            except Exception:
                pass

        if ev.get("catatan"):
            st.caption(ev["catatan"])

# ================================================================== TAB 3
with tab3:
    st.subheader("Tentang model")
    st.markdown(
        "- **Data:** Telco Customer Churn (Kaggle), 7.043 pelanggan, churn sekitar 26,5%.\n"
        "- **Model:** Random Forest dengan class weight 'balanced' di dalam pipeline "
        "(StandardScaler + One-Hot Encoding), dituning dengan GridSearchCV dan Stratified 5-Fold CV.\n"
        "- **Validasi:** data uji dipisahkan sebelum transformasi apa pun (bebas data leakage).\n"
        "- **Cara membaca skor:** skor bukan peluang pasti; gunakan untuk mengurutkan pelanggan "
        "menurut risiko. Ambang 40% dan 60% bersifat heuristik.\n"
        "- **Etika:** keputusan akhir tetap pada tim retensi; jangan memakai gender atau usia untuk "
        "menolak layanan atau membedakan harga."
    )
    if info:
        st.markdown("**Info model tersimpan**")
        st.json(info)
