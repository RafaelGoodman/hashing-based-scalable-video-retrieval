import torch.nn as nn

class TokenEmbedding(nn.Embedding):
    """
    Token Embedding for BERT-like models. This embedding layer converts token indices into dense vectors
    of fixed size (embed_size).
    """

    def __init__(self, frame_size, embed_size=512):
        """
        :param frame_size: The size of the vocabulary (number of unique tokens).
        :param embed_size: The dimension of the embedding vectors for each token.
        """
        super(TokenEmbedding, self).__init__(frame_size, embed_size, padding_idx=0)

