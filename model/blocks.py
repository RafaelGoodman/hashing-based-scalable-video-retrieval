import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer import TransformerBlock
from .utils import SublayerConnection, PositionwiseFeedForward
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "utils")))
from args import model_type

class RNNBlock(nn.Module):
    """RNN block for sequence modeling"""
    def __init__(self, hidden_size):
        super(RNNBlock, self).__init__()
        self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, hidden_size).
        Returns: 
            out: Tensor of shape (batch_size, seq_len, hidden_size)
        """
        out, _ = self.rnn(x)
        return out

class LSTMBlock(nn.Module):
    """LSTM block for sequence modeling"""
    def __init__(self, hidden_size):
        super(LSTMBlock, self).__init__()
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, hidden_size).
        Returns:
            out: Tensor of shape (batch_size, seq_len, hidden_size)
        """
        out, _ = self.lstm(x)
        return out

class CNNBlock(nn.Module):
    """1d-CNN block for sequence modeling"""
    def __init__(self, hidden_size):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv1d(in_channels=hidden_size, out_channels=hidden_size, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, hidden_size).
        Returns:
            out: Tensor of shape (batch_size, seq_len, hidden_size)
        """
        x = x.transpose(1, 2)  # (batch_size, hidden_size, seq_len)
        x = self.relu(self.conv(x))
        x = x.transpose(1, 2)  # (batch_size, seq_len, hidden_size)
        return x

# Returns the appropriate model block based on the selected model type
def get_block(model_type):
    """
    Args:
        model_type: "transformer", "rnn", "lstm", "cnn"
    Returns:
        nn.Module: The block corresponding to the model type
    """
    if model_type == "transformer":
        return TransformerBlock
    elif model_type == "rnn":
        return RNNBlock
    elif model_type == "lstm":
        return LSTMBlock
    elif model_type == "cnn":
        return CNNBlock
    else:
        raise ValueError(f"Unknown model type: {model_type}.")

