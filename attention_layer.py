"""
attention_layer.py — Shared Bahdanau Attention Layer
=====================================================
Defines BahdanauAttention with @keras.saving.register_keras_serializable()
so that .keras model files containing this layer can be saved and loaded
anywhere that imports this module first.

Import this module BEFORE calling keras.models.load_model() on any file
that contains a BahdanauAttention layer.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def get_bahdanau_attention_class():
    """
    Returns the BahdanauAttention class.

    NOTE: Registration via decorator is not used here because the keras version
    bundled with TensorFlow 2.x on Windows uses a different serialization registry
    than standalone Keras 3. Instead, always pass the returned class as
    custom_objects={"BahdanauAttention": BahdanauAttention} when calling
    keras.models.load_model().
    """
    import tensorflow as tf

    class BahdanauAttention(tf.keras.layers.Layer):
        """
        Additive (Bahdanau-style) attention over encoder timestep outputs.

        call(encoder_output) -> (context, attention_weights)
          encoder_output : (batch, timesteps, features)
          context        : (batch, features)  -- weighted sum
          attn_weights   : (batch, timesteps) -- softmax scores
        """
        def __init__(self, units, **kwargs):
            super().__init__(**kwargs)
            self.units = units
            self.W = tf.keras.layers.Dense(units, use_bias=False)
            self.V = tf.keras.layers.Dense(1, use_bias=False)

        def call(self, encoder_output):
            score   = self.V(tf.nn.tanh(self.W(encoder_output)))      # (B, T, 1)
            weights = tf.nn.softmax(score, axis=1)                     # (B, T, 1)
            context = tf.reduce_sum(weights * encoder_output, axis=1)  # (B, F)
            return context, tf.squeeze(weights, axis=-1)               # (B, F), (B, T)

        def get_config(self):
            config = super().get_config()
            config.update({"units": self.units})
            return config

        @classmethod
        def from_config(cls, config):
            # The original saved models may not have 'units' in their config
            # (the old get_config() forgot to save it). Default to 128 (GRU_UNITS*2).
            units = config.pop("units", 128)
            # Strip layer-level keys that aren't __init__ args
            for k in ("name", "trainable", "dtype"):
                config.pop(k, None)
            return cls(units=units, **config)

    return BahdanauAttention
