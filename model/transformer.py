import torch
import torch.nn as nn
from .attention import MultiHeadedAttention
from .utils import SublayerConnection, PositionwiseFeedForward

class TransformerBlock(nn.Module):
    """
    Transformer Block: Multi-Head Attention + Positionwise Feed Forward with Sublayer Connection.
    """

    def __init__(self, hidden, attn_heads, feed_forward_hidden, dropout, device="cpu"):
        """
        Args:
            hidden: Hidden size of the transformer model.
            attn_heads: Number of attention heads in multi-head attention.
            feed_forward_hidden: Size of the feed-forward network (typically 4 * hidden_size).
            dropout: Dropout rate for regularization.
            device: Device to run the model on ("cpu" or "cuda").
        """
        super(TransformerBlock, self).__init__()

        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        
        # Initialise layers
        # Multi-head Attention Layer
        self.attention = MultiHeadedAttention(h=attn_heads, d_model=hidden).to(self.device)
        
        # Feed-forward Layer
        self.feed_forward = PositionwiseFeedForward(d_model=hidden, d_ff=feed_forward_hidden, dropout=dropout).to(self.device)
        
        # Sublayer connections
        self.input_sublayer = SublayerConnection(size=hidden, dropout=dropout).to(self.device)
        self.output_sublayer = SublayerConnection(size=hidden, dropout=dropout).to(self.device)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(p=dropout).to(self.device)

    # Forward pass through transformer block
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, hidden)
        Returns: 
            self.dropout(x): Tensor after self-attention and feed-forward pass.
        """
        # Apply attention layer with sublayer connection
        x = self.input_sublayer(x, lambda _x: self.attention.forward(_x, _x, _x))

        # Apply feed-forward network with sublayer connection
        x = self.output_sublayer(x, self.feed_forward)

        # Apply dropout to the output
        return self.dropout(x)

