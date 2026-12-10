import sys
import os
import torch
import torch.nn as nn
from torch.autograd import Function

# Ensure correct path for args
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
from args import nbits, hidden_size, model_type
from model.bert import BERT
from model.transformer import TransformerBlock
from model.blocks import RNNBlock, LSTMBlock, CNNBlock


def get_model_block(model_type):
    if model_type == 'transformer':
        return TransformerBlock
    elif model_type == 'rnn':
        return RNNBlock
    elif model_type == 'lstm':
        return LSTMBlock
    elif model_type == 'cnn':
        return CNNBlock
    else:
        raise ValueError(f"Invalid model_type: {model_type}")


class Round3(Function):
    @staticmethod
    def forward(ctx, input, training=False, inplace=False):
        ctx.save_for_backward(input)
        return torch.round(input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        mask = (input != 0).float()
        return grad_output * mask, None, None


class BERTLM(nn.Module):
    """
    BERT-based Language Model with binary hash encoding and reconstruction
    """

    def __init__(self, frame_size, device="cpu"):
        super(BERTLM, self).__init__()
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")

        self.bert = BERT(
            frame_size, 
            hidden=hidden_size, 
            n_layers=1, 
            attn_heads=1, 
            dropout=0.1, 
            block=get_model_block(model_type), 
            device=self.device
        )

        self.binary = nn.Linear(hidden_size, nbits).to(self.device)
        self.restore = nn.Linear(nbits, frame_size).to(self.device)

    def hard_sigmoid(self, x):
        y = (x + 1.) / 2.
        return torch.clamp(y, 0, 1)

    def binary_tanh_unit(self, x):
        y = self.hard_sigmoid(x)
        return 2. * Round3.apply(y) - 1.

    def forward(self, x):
        x = x.to(self.device)
        hid = self.bert(x)
        z = self.binary(hid)
        bb = self.binary_tanh_unit(z)
        frame = self.restore(bb)
        return bb, frame, hid

