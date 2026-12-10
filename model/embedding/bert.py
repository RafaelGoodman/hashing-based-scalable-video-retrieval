import torch.nn as nn
from .token import TokenEmbedding
from .position import PositionalEmbedding
from .segment import SegmentEmbedding

class BERTEmbedding(nn.Module):
    """
    BERT Embedding that consists of:
        1. TokenEmbedding: Standard token embedding matrix.
        2. PositionalEmbedding: Adds positional information via sin/cos.
        3. SegmentEmbedding: Adds segment information (sent_A:1, sent_B:2).

    The sum of all these embeddings is the output of BERTEmbedding.
    """

    def __init__(self, frame_size, embed_size, dropout=0.1):
        """
        :param frame_size: Input frame size.
        :param embed_size: Embedding size for the token embeddings.
        :param dropout: Dropout rate for regularization.
        """
        super(BERTEmbedding, self).__init__()
        
        # Define embedding layers
        self.token = TokenEmbedding(frame_size=frame_size, embed_size=embed_size)
        self.position = PositionalEmbedding(d_model=self.token.embedding_dim)
        self.segment = SegmentEmbedding(embed_size=self.token.embedding_dim)
        
        # Mapping frames to embedding size
        self.frame_map = nn.Linear(frame_size, embed_size)
        
        # Dropout layer
        self.dropout = nn.Dropout(p=dropout)
        self.embed_size = embed_size

    def forward(self, sequence):
        """
        Forward pass through the BERT Embedding module.
        :param sequence: Input sequence tensor.
        :return: Output embedded sequence.
        """
        # Ensure the sequence is on the correct device (either CPU or CUDA)
        device = sequence.device

        # Apply frame map and positional embedding
        x1 = self.frame_map(sequence.to(self.frame_map.weight.device))
        x2 = self.position(sequence.to(self.position.pe.device))

        # Add embeddings together and apply dropout
        x = x1 + x2
        return self.dropout(x)

