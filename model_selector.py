from .transformer import TransformerBlock
from .rnn_block import RNNBlock
from .lstm_block import LSTMBlock
from .cnn1d_block import CNN1DBlock

def get_model_block(model_type, hidden, attn_heads=8, feed_forward_hidden=2048, dropout=0.1):
    if model_type == "transformer":
        return TransformerBlock(hidden, attn_heads, feed_forward_hidden, dropout)
    elif model_type == "rnn":
        return RNNBlock(hidden, dropout)
    elif model_type == "lstm":
        return LSTMBlock(hidden, dropout)
    elif model_type == "cnn":
        return CNN1DBlock(hidden, dropout)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

