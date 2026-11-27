"""TensorFlow image augmentation operations."""
import tensorflow as tf

_rotation = tf.keras.layers.RandomRotation(0.025, fill_mode="reflect")
_translation = tf.keras.layers.RandomTranslation(0.03, 0.03, fill_mode="reflect")
_zoom = tf.keras.layers.RandomZoom(0.05, fill_mode="reflect")


def augment_image(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Apply conservative radiograph augmentation while preserving labels."""
    image = tf.image.random_flip_left_right(image)
    image = _rotation(image[tf.newaxis, ...], training=True)[0]
    image = _translation(image[tf.newaxis, ...], training=True)[0]
    image = _zoom(image[tf.newaxis, ...], training=True)[0]
    image = tf.image.random_brightness(image, max_delta=0.05)
    image = tf.clip_by_value(image, -1.0, 1.0)
    return image, label
