import os
import uuid
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Basura: Etiquetar + Entrenar + Validar", page_icon="♻️", layout="centered")

DATA_TRAIN = "data/train"
DATA_VAL   = "data/val"
LOG_CSV    = "labels_log.csv"

MODEL_DIR   = "models"
MODEL_PATH  = os.path.join(MODEL_DIR, "garbage_cnn.keras")
CLASSES_TXT = os.path.join(MODEL_DIR, "classes.txt")

IMG_SIZE = (224, 224)

# Categorías iniciales (puedes cambiarlas)
BASE_CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic"]

# Entrenamiento: mínimos (ajústalos a tu clase)
MIN_TRAIN_TOTAL = 30         # total mínimo en train
MIN_VAL_TOTAL   = 10         # total mínimo en val
MIN_PER_CLASS_TRAIN = 5      # mínimo por clase en train (para evitar que falte una clase)
# =========================


# =========================
# HELPERS
# =========================
def ensure_base_folders():
    os.makedirs(DATA_TRAIN, exist_ok=True)
    os.makedirs(DATA_VAL, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

def sanitize_category(text: str) -> str:
    text = (text or "").strip().lower().replace(" ", "_")
    clean = []
    for ch in text:
        if ch.isalnum() or ch in ["_", "-"]:
            clean.append(ch)
    return "".join(clean)

def is_image_file(name: str) -> bool:
    name = name.lower()
    return name.endswith((".jpg", ".jpeg", ".png", ".webp"))

def discover_categories():
    """Descubre categorías desde carpetas + BASE_CATEGORIES."""
    ensure_base_folders()
    cats = set(BASE_CATEGORIES)

    for base in [DATA_TRAIN, DATA_VAL]:
        for name in os.listdir(base):
            p = os.path.join(base, name)
            if os.path.isdir(p):
                cats.add(name)

    return sorted([c for c in cats if c])

def ensure_category_dirs(category: str):
    os.makedirs(os.path.join(DATA_TRAIN, category), exist_ok=True)
    os.makedirs(os.path.join(DATA_VAL, category), exist_ok=True)

def save_label(img_pil: Image.Image, category: str, split: str, original_name: str = ""):
    """Guarda imagen etiquetada + log CSV."""
    ensure_base_folders()
    ensure_category_dirs(category)

    img_pil = img_pil.convert("RGB")

    file_id = str(uuid.uuid4())[:8]
    base_name = os.path.splitext(original_name)[0] if original_name else "img"
    base_name = sanitize_category(base_name)[:40] or "img"

    filename = f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{base_name}_{file_id}.jpg"

    base_dir = DATA_TRAIN if split == "train" else DATA_VAL
    out_path = os.path.join(base_dir, category, filename)
    img_pil.save(out_path, "JPEG", quality=95)

    row = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "filename": filename,
        "original": original_name,
        "category": category,
        "split": split,
        "path": out_path,
    }

    if os.path.exists(LOG_CSV):
        df = pd.read_csv(LOG_CSV)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(LOG_CSV, index=False)
    return out_path

def count_images_by_split():
    """Cuenta SOLO archivos imagen por clase en train y val."""
    cats = discover_categories()
    stats = []
    for c in cats:
        tr = os.path.join(DATA_TRAIN, c)
        va = os.path.join(DATA_VAL, c)

        n_tr = len([f for f in os.listdir(tr) if is_image_file(f)]) if os.path.exists(tr) else 0
        n_va = len([f for f in os.listdir(va) if is_image_file(f)]) if os.path.exists(va) else 0

        stats.append({"categoria": c, "train": n_tr, "val": n_va, "total": n_tr + n_va})
    return pd.DataFrame(stats)

def model_available():
    return os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_TXT)

@st.cache_resource
def load_model():
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_PATH)

def load_classes():
    with open(CLASSES_TXT, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def predict(img_pil: Image.Image, class_names):
    import tensorflow as tf

    img = img_pil.convert("RGB").resize(IMG_SIZE)
    x = np.array(img, dtype=np.float32)
    x = np.expand_dims(x, axis=0)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    preds = load_model().predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    return class_names[idx], float(preds[idx]), preds

def check_dataset_ready(df_stats: pd.DataFrame):
    """Valida si hay suficientes imágenes guardadas en disco."""
    if df_stats.empty:
        return False, "No hay carpetas/clases creadas todavía."

    total_train = int(df_stats["train"].sum())
    total_val   = int(df_stats["val"].sum())

    # al menos 2 clases con datos
    classes_with_train = df_stats[df_stats["train"] > 0]
    if len(classes_with_train) < 2:
        return False, "Necesitas al menos 2 categorías con imágenes en TRAIN."

    # mínimos globales
    if total_train < MIN_TRAIN_TOTAL:
        return False, f"TRAIN muy pequeño: {total_train}. Mínimo recomendado: {MIN_TRAIN_TOTAL}."
    if total_val < MIN_VAL_TOTAL:
        return False, f"VAL muy pequeño: {total_val}. Mínimo recomendado: {MIN_VAL_TOTAL}."

    # mínimo por clase (train)
    low = df_stats[df_stats["train"] < MIN_PER_CLASS_TRAIN]
    if len(low) > 0:
        faltan = ", ".join([f"{r['categoria']}({int(r['train'])})" for _, r in low.iterrows()])
        return False, f"Algunas clases tienen muy pocas imágenes en TRAIN (mín {MIN_PER_CLASS_TRAIN}): {faltan}"

    return True, "OK"


# =========================
# UI
# =========================
st.title("♻️ Clasificador de Basura (Demo completo)")
st.caption("Sube muchas imágenes, etiqueta, entrena una red neuronal y valida predicciones.")

tab1, tab2, tab3 = st.tabs(["📝 Etiquetar (múltiple)", "🏋️ Entrenar", "✅ Validar"])

# -------------------------
# TAB 1: ETIQUETAR MULTIPLE
# -------------------------
with tab1:
    st.subheader("1) Etiquetar imágenes (subir muchas)")

    cats = discover_categories()
    files = st.file_uploader(
        "Sube una o muchas imágenes (jpg/png)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True
    )

    split = st.radio("¿Dónde guardarlas?", ["train", "val"], horizontal=True)

    option = st.selectbox("Categoría", cats + ["Otra..."])
    if option == "Otra...":
        typed = st.text_input("Escribe nueva categoría (ej: organico, electronicos)")
        category = sanitize_category(typed)
    else:
        category = option

    st.caption("Modo A: Guardar TODAS con la misma categoría (rápido). Modo B: Etiquetar UNA por UNA.")

    colA, colB = st.columns(2)
    bulk_mode = colA.checkbox("Modo A: Guardar TODAS (misma categoría)", value=True)
    one_by_one = colB.checkbox("Modo B: Una por una", value=False)

    if bulk_mode and one_by_one:
        st.warning("Selecciona solo un modo (A o B).")

    # ----- MODO A: LOTE -----
    if files and bulk_mode and not one_by_one:
        st.write(f"Imágenes cargadas: **{len(files)}**")
        if st.button("✅ Guardar todas ahora"):
            if not category:
                st.error("Selecciona o escribe una categoría válida.")
            else:
                ok = 0
                for f in files:
                    img = Image.open(f)
                    save_label(img, category, split, original_name=f.name)
                    ok += 1
                st.success(f"✅ Guardadas {ok} imágenes en {split}/{category}/ (en disco).")
                st.rerun()

    # ----- MODO B: UNA POR UNA -----
    if files and one_by_one and not bulk_mode:
        if "idx_label" not in st.session_state:
            st.session_state.idx_label = 0

        total = len(files)
        i = st.session_state.idx_label

        st.write(f"Imagen **{i+1}** de **{total}**")
        img = Image.open(files[i])
        st.image(img, caption=files[i].name, use_container_width=True)

        cats2 = discover_categories()
        opt2 = st.selectbox("Categoría para esta imagen", cats2 + ["Otra..."], key=f"cat_one_{i}")
        if opt2 == "Otra...":
            typed2 = st.text_input("Nueva categoría para esta imagen", key=f"typed_one_{i}")
            cat_img = sanitize_category(typed2)
        else:
            cat_img = opt2

        c1, c2, c3 = st.columns(3)
        if c1.button("💾 Guardar"):
            if not cat_img:
                st.error("Categoría inválida.")
            else:
                save_label(img, cat_img, split, original_name=files[i].name)
                st.success(f"Guardada en {split}/{cat_img}/")
        if c2.button("➡️ Siguiente"):
            st.session_state.idx_label = min(i + 1, total - 1)
            st.rerun()
        if c3.button("⬅️ Anterior"):
            st.session_state.idx_label = max(i - 1, 0)
            st.rerun()

    st.divider()
    st.subheader("📊 Conteo REAL (imágenes guardadas en disco)")
    df_stats = count_images_by_split()
    st.dataframe(df_stats, use_container_width=True)

    st.subheader("📒 Últimas etiquetas")
    if os.path.exists(LOG_CSV):
        st.dataframe(pd.read_csv(LOG_CSV).tail(20), use_container_width=True)
    else:
        st.info("Aún no hay etiquetas guardadas.")

# -------------------------
# TAB 2: ENTRENAR
# -------------------------
with tab2:
    st.subheader("2) Entrenar red neuronal (MobileNetV2)")

    df_stats = count_images_by_split()
    st.dataframe(df_stats, use_container_width=True)

    ok, msg = check_dataset_ready(df_stats)
    if ok:
        st.success("Dataset listo para entrenar ✅")
    else:
        st.warning(f"Dataset NO listo: {msg}")

    col1, col2 = st.columns(2)
    with col1:
        epochs_1 = st.number_input("Épocas (fase 1)", min_value=1, max_value=50, value=8)
        batch = st.selectbox("Batch size", [8, 16, 32, 64], index=2)
    with col2:
        epochs_2 = st.number_input("Épocas (fine-tuning)", min_value=0, max_value=30, value=4)
        lr1 = st.select_slider("LR fase 1", options=[1e-4, 3e-4, 1e-3], value=1e-3)
        lr2 = st.select_slider("LR fine-tuning", options=[1e-5, 3e-5, 1e-4], value=1e-4)

    if st.button("🏋️ Entrenar y guardar modelo", disabled=not ok):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        # Clases desde carpetas de TRAIN (orden estable)
        class_names = sorted([d for d in os.listdir(DATA_TRAIN) if os.path.isdir(os.path.join(DATA_TRAIN, d))])

        # Guardar clases
        ensure_base_folders()
        with open(CLASSES_TXT, "w", encoding="utf-8") as f:
            for c in class_names:
                f.write(c + "\n")

        # Datasets
        train_ds = tf.keras.utils.image_dataset_from_directory(
            DATA_TRAIN, image_size=IMG_SIZE, batch_size=int(batch), label_mode="int"
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            DATA_VAL, image_size=IMG_SIZE, batch_size=int(batch), label_mode="int"
        )

        AUTOTUNE = tf.data.AUTOTUNE
        train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
        val_ds = val_ds.cache().prefetch(AUTOTUNE)

        # Augmentation
        aug = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ])

        # Base
        base = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            include_top=False,
            weights="imagenet",
        )
        base.trainable = False

        inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        x = aug(inputs)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(len(class_names), activation="softmax")(x)
        model = keras.Model(inputs, outputs)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=float(lr1)),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        p = st.progress(0, text="Entrenando fase 1...")
        hist1 = model.fit(train_ds, validation_data=val_ds, epochs=int(epochs_1), verbose=0)
        p.progress(60, text="Fine-tuning...")

        if int(epochs_2) > 0:
            base.trainable = True
            for layer in base.layers[:-40]:
                layer.trainable = False

            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=float(lr2)),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            hist2 = model.fit(train_ds, validation_data=val_ds, epochs=int(epochs_2), verbose=0)
        else:
            hist2 = None

        model.save(MODEL_PATH)
        p.progress(100, text="✅ Modelo guardado")

        st.success(f"Modelo guardado en: {MODEL_PATH}")
        st.write(f"Val accuracy final: **{(hist2.history['val_accuracy'][-1] if hist2 else hist1.history['val_accuracy'][-1]):.3f}**")
        st.rerun()

# -------------------------
# TAB 3: VALIDAR
# -------------------------
with tab3:
    st.subheader("3) Validar predicción")

    file = st.file_uploader("Sube una imagen para validar", type=["jpg", "jpeg", "png", "webp"], key="upl_validate")
    cats_now = discover_categories()
    expected = st.selectbox("Categoría esperada (opcional)", ["(no sé)"] + cats_now)

    if file:
        img = Image.open(file)
        st.image(img, caption="Imagen a validar", use_container_width=True)

        if model_available():
            class_names = load_classes()
            pred_class, conf, probs = predict(img, class_names)

            st.write(f"**Predicción:** `{pred_class}`")
            st.write(f"**Confianza:** {conf:.2%}")

            if expected != "(no sé)":
                if pred_class == expected:
                    st.success("✅ Coincide con la categoría esperada.")
                else:
                    st.error("❌ No coincide con la categoría esperada.")

            st.subheader("Probabilidades")
            for i, c in enumerate(class_names):
                st.progress(float(probs[i]), text=f"{c}: {probs[i]:.2%}")
        else:
            st.warning("Aún no hay modelo entrenado. Ve a 🏋️ Entrenar.")
