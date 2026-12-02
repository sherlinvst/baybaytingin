import keras
from keras import layers

from src import config


def build_cnn(num_classes, img_size=config.IMG_SIZE, augment=True,
              conv_dropout=0.25, dense_dropout=0.5):
    inputs = keras.Input(shape=(img_size, img_size, 1))
    x = inputs

    # training only
    if augment:
        x = layers.RandomRotation(0.03, fill_mode="constant", fill_value=0.0)(x)
        x = layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0)(x)
        x = layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0)(x)

    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

        x = layers.MaxPooling2D()(x)

        x = layers.Dropout(conv_dropout)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dense_dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baybayin_cnn")