import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import Model


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 30
NUM_FEATURES = 20

D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
LSTM_UNITS = 64
DROPOUT = 0.2


# ============================================================
# POSITIONAL ENCODING
# ============================================================

@tf.keras.utils.register_keras_serializable()
class PositionalEncoding(layers.Layer):

    def __init__(
        self,
        sequence_length,
        d_model,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.sequence_length = sequence_length
        self.d_model = d_model

        position = tf.range(
            start=0,
            limit=sequence_length,
            delta=1,
            dtype=tf.float32
        )[:, tf.newaxis]

        dimension = tf.range(
            start=0,
            limit=d_model,
            delta=1,
            dtype=tf.float32
        )[tf.newaxis, :]

        angle_rates = (
            1
            / tf.pow(
                10000.0,
                (2 * (dimension // 2))
                / tf.cast(d_model, tf.float32)
            )
        )

        angle_rads = position * angle_rates

        # Even indices
        sines = tf.sin(
            angle_rads[:, 0::2]
        )

        # Odd indices
        cosines = tf.cos(
            angle_rads[:, 1::2]
        )

        # Interleave sine and cosine
        pos_encoding = tf.concat(
            [
                sines,
                cosines
            ],
            axis=-1
        )

        # Ensure exact d_model dimension
        pos_encoding = pos_encoding[:, :d_model]

        self.pos_encoding = pos_encoding[
            tf.newaxis,
            ...
        ]

    def call(self, inputs):

        return (
            inputs
            + self.pos_encoding[
                :, :tf.shape(inputs)[1], :
            ]
        )

    def get_config(self):

        config = super().get_config()

        config.update({

            "sequence_length":
                self.sequence_length,

            "d_model":
                self.d_model

        })

        return config


# ============================================================
# TRANSFORMER ENCODER
# ============================================================

@tf.keras.utils.register_keras_serializable()
class TransformerEncoder(layers.Layer):

    def __init__(
        self,
        d_model,
        num_heads,
        ff_dim,
        dropout=0.2,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

        self.attention = (
            layers.MultiHeadAttention(

                num_heads=num_heads,

                key_dim=d_model // num_heads,

                dropout=dropout,

                name="multi_head_attention"
            )
        )

        self.feed_forward = tf.keras.Sequential([

            layers.Dense(
                ff_dim,
                activation="relu"
            ),

            layers.Dense(
                d_model
            )

        ], name="feed_forward")

        self.layer_norm_1 = (
            layers.LayerNormalization(
                epsilon=1e-6,
                name="attention_layer_norm"
            )
        )

        self.layer_norm_2 = (
            layers.LayerNormalization(
                epsilon=1e-6,
                name="ffn_layer_norm"
            )
        )

        self.dropout_1 = (
            layers.Dropout(dropout)
        )

        self.dropout_2 = (
            layers.Dropout(dropout)
        )

    def call(
        self,
        inputs,
        training=False
    ):

        # ----------------------------------------------------
        # SELF ATTENTION
        # ----------------------------------------------------

        attention_output = self.attention(

            inputs,

            inputs,

            training=training
        )

        attention_output = (
            self.dropout_1(
                attention_output,
                training=training
            )
        )

        # ----------------------------------------------------
        # RESIDUAL CONNECTION
        # ----------------------------------------------------

        out_1 = self.layer_norm_1(

            inputs
            + attention_output
        )

        # ----------------------------------------------------
        # FEED FORWARD
        # ----------------------------------------------------

        ff_output = self.feed_forward(

            out_1,

            training=training
        )

        ff_output = (
            self.dropout_2(
                ff_output,
                training=training
            )
        )

        # ----------------------------------------------------
        # SECOND RESIDUAL CONNECTION
        # ----------------------------------------------------

        output = self.layer_norm_2(

            out_1
            + ff_output
        )

        return output

    def get_config(self):

        config = super().get_config()

        config.update({

            "d_model":
                self.d_model,

            "num_heads":
                self.num_heads,

            "ff_dim":
                self.ff_dim,

            "dropout":
                self.dropout_rate

        })

        return config


# ============================================================
# ATTENTION POOLING
# ============================================================

@tf.keras.utils.register_keras_serializable()
class AttentionPooling(layers.Layer):

    def __init__(
        self,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.score = layers.Dense(
            1,
            name="attention_score"
        )

    def call(self, inputs):

        scores = self.score(
            inputs
        )

        weights = tf.nn.softmax(
            scores,
            axis=1
        )

        context = tf.reduce_sum(

            inputs * weights,

            axis=1

        )

        return context

    def get_config(self):

        return super().get_config()


# ============================================================
# BUILD HYBRID TRANSFORMER-BiLSTM
# ============================================================

def build_hybrid_model(

    sequence_length=SEQUENCE_LENGTH,

    num_features=NUM_FEATURES,

    d_model=D_MODEL,

    num_heads=NUM_HEADS,

    ff_dim=FF_DIM,

    lstm_units=LSTM_UNITS,

    dropout=DROPOUT

):

    # ========================================================
    # INPUT
    # ========================================================

    inputs = layers.Input(

        shape=(

            sequence_length,

            num_features

        ),

        name="sensor_input"

    )

    # ========================================================
    # FEATURE PROJECTION
    # ========================================================

    x = layers.Dense(

        d_model,

        kernel_initializer="he_normal",

        name="feature_projection"

    )(inputs)

    x = layers.LayerNormalization(

        epsilon=1e-6,

        name="projection_normalization"

    )(x)

    # ========================================================
    # POSITIONAL ENCODING
    # ========================================================

    x = PositionalEncoding(

        sequence_length=

            sequence_length,

        d_model=

            d_model,

        name="positional_encoding"

    )(x)

    # ========================================================
    # TRANSFORMER
    # ========================================================

    x = TransformerEncoder(

        d_model=d_model,

        num_heads=num_heads,

        ff_dim=ff_dim,

        dropout=dropout,

        name="transformer_encoder"

    )(x)

    # ========================================================
    # BiLSTM
    # ========================================================

    x = layers.Bidirectional(

        layers.LSTM(

            lstm_units,

            return_sequences=True,

            dropout=dropout,

            recurrent_dropout=0.0,

            kernel_initializer="glorot_uniform"

        ),

        name="bidirectional_lstm"

    )(x)

    # ========================================================
    # ATTENTION POOLING
    # ========================================================

    x = AttentionPooling(

        name="attention_pooling"

    )(x)

    # ========================================================
    # REGRESSION HEAD
    # ========================================================

    x = layers.Dense(

        64,

        activation="relu",

        kernel_initializer="he_normal",

        name="dense_64"

    )(x)

    x = layers.LayerNormalization(

        epsilon=1e-6,

        name="head_normalization"

    )(x)

    x = layers.Dropout(

        dropout,

        name="dropout_64"

    )(x)

    x = layers.Dense(

        32,

        activation="relu",

        kernel_initializer="he_normal",

        name="dense_32"

    )(x)

    x = layers.Dropout(

        dropout,

        name="dropout_32"

    )(x)

    # ========================================================
    # RUL OUTPUT
    # ========================================================
    #
    # IMPORTANT:
    # This is a regression problem.
    #
    # Therefore use LINEAR activation instead of SIGMOID.
    #
    # RUL target range:
    # 0 - 125
    #
    # ========================================================

    output = layers.Dense(

        1,

        activation="linear",

        name="rul_prediction"

    )(x)

    # ========================================================
    # MODEL
    # ========================================================

    model = Model(

        inputs=inputs,

        outputs=output,

        name="Hybrid_Transformer_BiLSTM"

    )

    return model