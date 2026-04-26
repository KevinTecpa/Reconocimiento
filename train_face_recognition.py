# train_face_recognition.py
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------
# Configuración (ajusta)
# ----------------------------
CELEBA_IMAGES_DIR = r"C:\Users\tecpa\OneDrive\Escritorio\Redes Neuronales\Reconocimiento\img_align_celeba\img_align_celeba"  # carpeta con imágenes CelebA
CELEBA_ATTRS_CSV  = r"C:\Users\tecpa\OneDrive\Escritorio\Redes Neuronales\Reconocimiento\list_attr_celeba.csv"  # CSV con 40 atributos
OUTPUT_DIR = "./models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Rutas para dataset binario (tu rostro vs no rostro)
# Estructura esperada: FACE_TRAIN_DIR/train/face, FACE_TRAIN_DIR/train/not_face, etc.
FACE_BASE_DIR = "/ruta/a/face_dataset"
FACE_TRAIN_DIR = os.path.join(FACE_BASE_DIR, "train")
FACE_VAL_DIR   = os.path.join(FACE_BASE_DIR, "val")
FACE_TEST_DIR  = os.path.join(FACE_BASE_DIR, "test")

IMAGE_SIZE = (160, 160)   # cambiar según GPU memoria
BATCH_SIZE = 32
EPOCHS_PRETRAIN = 10      # ajustar: preentrenamiento sobre CelebA
EPOCHS_CLASSIFIER = 8     # ajustar: entrenamiento del clasificador binario
EPOCHS_FINETUNE = 6       # ajustar: fine-tune (opcional)

# ----------------------------
# Utilidades
# ----------------------------
def build_base_model(input_shape=IMAGE_SIZE + (3,), base_trainable=False):
    """
    Crea un backbone pre-entrenado (MobileNetV2) sin la parte top.
    Se usa aquí como ejemplo para acelerar el desarrollo.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet", pooling="avg"
    )
    base.trainable = base_trainable
    return base

# ----------------------------
# 1) PRE-ENTRENAR EN CELEBA (predicción de 40 atributos)
# ----------------------------
def prepare_celeba_generators(images_dir, attrs_csv, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE):
    """
    Prepara un generator que devuelve tuplas (x, y_multilabel) para CelebA.
    Se asume que el CSV tiene primera columna 'image_id' y luego 40 columnas de atributos con valores: -1/1
    """
    df = pd.read_csv(attrs_csv)
    # Si el archivo tiene formato con encabezado distinto, adapta aquí
    # Ejemplo de conversión de -1/1 a 0/1:
    attr_cols = df.columns[1:]  # asumiendo primera columna es filename
    df[attr_cols] = (df[attr_cols] == 1).astype(int)

    # Agregar ruta completa
    df['file_path'] = df[df.columns[0]].apply(lambda x: os.path.join(images_dir, x))

    # Split simple (puedes usar split más riguroso)
    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)

    # Generators con ImageDataGenerator (rescale + augment)
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        horizontal_flip=True,
        rotation_range=10,
        width_shift_range=0.07,
        height_shift_range=0.07,
        shear_range=0.05,
        zoom_range=0.08
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_dataframe(
        train_df,
        x_col='file_path',
        y_col=list(attr_cols),
        target_size=image_size,
        class_mode='raw',   # raw para multilabel
        batch_size=batch_size,
        shuffle=True
    )
    val_gen = val_datagen.flow_from_dataframe(
        val_df,
        x_col='file_path',
        y_col=list(attr_cols),
        target_size=image_size,
        class_mode='raw',
        batch_size=batch_size,
        shuffle=False
    )
    return train_gen, val_gen, len(attr_cols)

def build_attr_model(num_attrs, input_shape=IMAGE_SIZE + (3,)):
    base = build_base_model(input_shape=input_shape, base_trainable=False)
    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_attrs, activation="sigmoid")(x)  # multilabel
    model = models.Model(inputs, outputs, name="attr_model")
    return model, base

def train_celeba():
    print("Preparando generadores CelebA...")
    train_gen, val_gen, num_attrs = prepare_celeba_generators(CELEBA_IMAGES_DIR, CELEBA_ATTRS_CSV)
    print("Construyendo modelo de atributos...")
    model, base = build_attr_model(num_attrs)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['AUC']
    )
    model.summary()
    ckpt_path = os.path.join(OUTPUT_DIR, "celeba_attr_model.h5")
    cb = [
        callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    ]
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PRETRAIN,
        callbacks=cb
    )
    print(f"Modelo de atributos guardado en: {ckpt_path}")
    return ckpt_path

# ----------------------------
# 2) CONSTRUIR EXTRACTOR + CLASIFICADOR BINARIO
# ----------------------------
def build_binary_classifier_from_saved(attr_model_path, input_shape=IMAGE_SIZE + (3,)):
    """
    Carga el modelo de atributos y reutiliza el backbone (todas las capas convolucionales)
    para añadir un clasificador binario (mi rostro / no mi rostro).
    """
    # Cargar el modelo entrenado
    print("Cargando modelo de atributos entrenado...")
    attr_model = tf.keras.models.load_model(attr_model_path)
    # Extraer la parte convolucional: asumimos que el penúltimo layer antes del Dense grande
    # contiene la representación; aquí elegimos todas las capas hasta la última Dense de atributos
    # Para mayor control, podrías guardar y cargar el 'base' por separado.
    # Buscamos la primera Dense que tenga salida de tamaño num_attrs y recortamos antes de ella.
    # En el ejemplo anterior, la salida densa final se llama 'dense' (puede variar).
    # Aquí reconstruimos un nuevo base usando MobileNetV2 para simplificar y garantizar portabilidad.
    base = build_base_model(input_shape=input_shape, base_trainable=False)

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs, name="face_binary_model")
    return model, base

def prepare_face_generators(train_dir, val_dir, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE):
    """
    Prepara generadores para la tarea binaria con estructura de carpetas.
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.08,
        height_shift_range=0.08,
        shear_range=0.05,
        zoom_range=0.1,
        horizontal_flip=True
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    return train_gen, val_gen

def train_binary_classifier(attr_model_path):
    print("Preparando datos para clasificador binario...")
    train_gen, val_gen = prepare_face_generators(FACE_TRAIN_DIR, FACE_VAL_DIR)

    print("Construyendo modelo binario (usando backbone pre-entrenado)...")
    model, base = build_binary_classifier_from_saved(attr_model_path)
    # Congelar backbone (ya está congelado en build_base_model)
    base.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    model.summary()
    ckpt_path = os.path.join(OUTPUT_DIR, "face_binary_frozen.h5")
    cb = [
        callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1)
    ]
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_CLASSIFIER,
        callbacks=cb
    )
    print(f"Clasificador binario guardado en: {ckpt_path}")
    return ckpt_path, model, base

# ----------------------------
# 3) FINE-TUNE (descongelar algunas capas superiores del backbone)
# ----------------------------
def fine_tune_binary(model, base, train_dir=FACE_TRAIN_DIR, val_dir=FACE_VAL_DIR, unfreeze_at_layer=100):
    """
    Descongela las últimas capas del backbone para un ajuste fino.
    unfreeze_at_layer: índice de capa del backbone desde el que descongelar.
    """
    # Por simplicidad, asumimos que `base` es un modelo Keras y hacemos:
    print("Descongelando algunas capas del backbone para fine-tuning...")
    base.trainable = True
    # Si quieres ser más fino, descongela sólo desde una cierta capa:
    for i, layer in enumerate(base.layers):
        if i < unfreeze_at_layer:
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-5),  # lr menor para fine-tune
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    train_gen, val_gen = prepare_face_generators(train_dir, val_dir)
    ckpt_path = os.path.join(OUTPUT_DIR, "face_binary_finetuned.h5")
    cb = [
        callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    ]
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FINETUNE,
        callbacks=cb
    )
    print(f"Modelo fine-tune guardado en: {ckpt_path}")
    return ckpt_path

# ----------------------------
# 4) MAIN: ejecutar todo
# ----------------------------
if __name__ == "__main__":
    # 1) Pre-entrenar en CelebA
    # Si ya tienes un modelo preentrenado (celeba_attr_model.h5), puedes comentar la llamada.
    ckpt_celeba = train_celeba()

    # 2) Construir clasificador binario desde el backbone (aquí usamos backbone nuevo pero basado en MobileNetV2)
    ckpt_bin, bin_model, base = train_binary_classifier(ckpt_celeba)

    # 3) Fine-tune (opcional)
    # Ajusta 'unfreeze_at_layer' según cuántas capas quieras descongelar del backbone.
    fine_tuned_ckpt = fine_tune_binary(bin_model, base, unfreeze_at_layer=100)

    print("Proceso terminado.")
