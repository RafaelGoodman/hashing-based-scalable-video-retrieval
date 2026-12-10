import sys
import os
import torch
import torch.nn as nn

# Ensure correct path for args
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
from args import model_type
from .blocks import get_block
from .embedding import BERTEmbedding


class BERT(nn.Module):
    """
    BERT model: Bidirectional Encoder Representations from Transformers.
    """

    def __init__(self, frame_size, hidden=768, n_layers=12, attn_heads=12, dropout=0.1, block=None, device="cpu"):
        """
        :param frame_size: Size of the input frames.
        :param hidden: Hidden size for the BERT model.
        :param n_layers: Number of transformer layers.
        :param attn_heads: Number of attention heads in each transformer layer.
        :param dropout: Dropout rate.
        :param block: Custom transformer block (optional).
        :param device: Device to run the model on ("cpu" or "cuda").
        """
        super(BERT, self).__init__()

        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.hidden = hidden
        self.n_layers = n_layers
        self.attn_heads = attn_heads
        self.feed_forward_hidden = hidden * 4  # BERT's feed-forward network hidden size

        # Embedding layer for BERT (sum of positional, segment, and token embeddings)
        self.embedding = BERTEmbedding(frame_size=frame_size, embed_size=hidden).to(self.device)

        # Use passed block class or default from `get_block`
        BlockClass = block if block else get_block(model_type)

        # Construct N layers of the selected transformer block
        if model_type == 'transformer':
            self.blocks = nn.ModuleList([
                BlockClass(hidden, attn_heads, self.feed_forward_hidden, dropout, device=self.device) for _ in range(n_layers)
            ])
        else:
            self.blocks = nn.ModuleList([
                BlockClass(hidden) for _ in range(n_layers)
            ])

    def forward(self, x):
        """
        Forward pass through the BERT model.
        :param x: Input sequence.
        :return: Output after passing through all transformer blocks.
        """
        x = self.embedding(x)  # Embed the input sequence

        # Pass the embedded input through each transformer block
        for block in self.blocks:
            x = block(x)

        return x

