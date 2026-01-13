import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ==== CONFIG ====
TRAIN_DIR = "data/train"
VAL_DIR   = "data/val"
IMG_SIZE  = (224, 224)
BATCH     = 32
EPOCHS    = 12
MODEL_OUT = "models/garbage_cnn.keras"

os.makedirs("models", exist_ok=True)

# ==== CARGA DE DATOS ====
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="int"
)

class_names = train_ds.class_names
print("Clases:", class_names)

# ==== OPTIMIZACIÓN PIPELINE ====
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==== AUGMENTATION ====
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10),
])

# ==== MODELO CNN (TRANSFER LEARNING) ====
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights="imagenet"
)
base.trainable = False  # primero congelado

inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ==== ENTRENAMIENTO 1 ====
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# ==== (OPCIONAL) FINE-TUNING ====
base.trainable = True
# entrenar solo las últimas capas para no “dañar” pesos pre-entrenados
for layer in base.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(train_ds, validation_data=val_ds, epochs=6)

# ==== GUARDAR MODELO ====
model.save(MODEL_OUT)
print("Modelo guardado en:", MODEL_OUT)

# Guardar clases en un txt (para la app)
with open("models/classes.txt", "w", encoding="utf-8") as f:
    for c in class_names:
        f.write(c + "\n")
print("Clases guardadas en models/classes.txt")
