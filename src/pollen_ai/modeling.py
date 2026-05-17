from __future__ import annotations


def build_vgg_classifier(
    resolution: int,
    output_classes: int,
    activation: str = "softmax",
    deep_head: bool = True,
):
    """Build the thesis baseline model with TensorFlow/Keras 2.x."""
    import tensorflow as tf

    base_model = tf.keras.applications.VGG16(
        input_shape=(resolution, resolution, 3),
        include_top=False,
        weights="imagenet",
    )
    for layer in base_model.layers[:3]:
        layer.trainable = False

    inputs = tf.keras.Input(shape=(resolution, resolution, 3))
    x = base_model.layers[3](inputs)
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    if deep_head:
        x = tf.keras.layers.Conv2D(512, (3, 3), activation="relu", padding="same")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dropout(0.5, seed=7)(x)
        x = tf.keras.layers.Dense(1024, activation="relu")(x)
    else:
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dropout(0.5, seed=7)(x)
        x = tf.keras.layers.Dense(512, activation="relu")(x)

    outputs = tf.keras.layers.Dense(output_classes, activation=activation, dtype="float32")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)
