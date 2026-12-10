import torch.nn as nn
import torch
import math

class PositionalEmbedding(nn.Module):
    """
    Positional Encoding module to provide positional information to the model.
    This encoding is used in transformer models to capture the position of tokens
    in the input sequence. The encoding is added to the token embeddings.
    """

    def __init__(self, d_model, max_len=512):
        """
        :param d_model: Dimensionality of the embedding.
        :param max_len: Maximum length of the input sequence.
        """
        super(PositionalEmbedding, self).__init__()

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        # Apply sine to even indices and cosine to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)  # register buffer to prevent gradient computation

    def forward(self, x):
        """
        Forward pass to get the positional encodings.
        :param x: Input tensor of shape (batch_size, seq_len, embedding_dim).
        :return: Positional encodings for the sequence.
        """
        return self.pe[:, :x.size(1)].to(x.device)

