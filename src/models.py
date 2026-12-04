"""Model architectures: Custom CNN and Transfer Learning (ResNet50, MobileNetV2, EfficientNetB0)."""

from typing import Callable, Dict, Tuple, Type

import tensorflow as tf

from src.config import IMG_SIZE, LEARNING_RATE

BACKBONE_REGISTRY: Dict[str, Tuple[Type[tf.keras.Model], Callable]] = {
    "ResNet50": (
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet50.preprocess_input,
    ),
    "MobileNetV2": (
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
    ),
    "EfficientNetB0": (
        tf.keras.applications.EfficientNetB0,
        tf.keras.applications.efficientnet.preprocess_input,
    ),
}


def compile_binary_classifier(
    model: tf.keras.Model, learning_rate: float = LEARNING_RATE
) -> tf.keras.Model:
    """Compile binary classification model with Adam and standard metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (*IMG_SIZE, 3),
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """Build a Custom CNN with Conv, BatchNorm, MaxPooling, Dropout, and Dense layers."""
    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    x = inputs

    for idx, filters in enumerate((32, 64, 128, 256)):
        x = tf.keras.layers.Conv2D(
            filters, kernel_size=3, padding="same", use_bias=False, name=f"conv_{idx+1}a"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{idx+1}a")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu_{idx+1}a")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{idx+1}")(x)
        x = tf.keras.layers.Dropout(0.2 if idx < 2 else 0.3, name=f"drop_{idx+1}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="fc_1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_fc")(x)
    x = tf.keras.layers.Dropout(0.4, name="drop_fc")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="CustomCNN")
    return compile_binary_classifier(model, learning_rate=learning_rate)


@tf.keras.utils.register_keras_serializable(package="aerial")
class BackbonePreprocess(tf.keras.layers.Layer):
    """Serializable preprocessing layer mapping [0, 1] RGB inputs to backbone expectations."""

    def __init__(self, backbone_name: str, **kwargs):
        super().__init__(**kwargs)
        self.backbone_name = backbone_name
        if backbone_name not in BACKBONE_REGISTRY:
            raise ValueError(f"Unsupported backbone '{backbone_name}'.")
        self._preprocess_fn = BACKBONE_REGISTRY[backbone_name][1]

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return self._preprocess_fn(inputs * 255.0)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"backbone_name": self.backbone_name})
        return config


def build_transfer_model(
    backbone_name: str = "MobileNetV2",
    input_shape: Tuple[int, int, int] = (*IMG_SIZE, 3),
    learning_rate: float = LEARNING_RATE,
    trainable_base: bool = False,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build a Transfer Learning classifier expecting [0, 1] normalized RGB inputs."""
    if backbone_name not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. Choose from {list(BACKBONE_REGISTRY.keys())}."
        )

    backbone_cls, _ = BACKBONE_REGISTRY[backbone_name]
    base_model = backbone_cls(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = trainable_base

    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    x = BackbonePreprocess(backbone_name, name="backbone_preprocess")(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_head")(x)
    x = tf.keras.layers.Dropout(0.35, name="drop_head")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="fc_head")(x)
    x = tf.keras.layers.Dropout(0.25, name="drop_head_2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"Transfer_{backbone_name}")
    return compile_binary_classifier(model, learning_rate=learning_rate), base_model
