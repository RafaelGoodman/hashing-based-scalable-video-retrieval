import torch.nn as nn

class SegmentEmbedding(nn.Embedding):
    """
    Segment Embedding for BERT-like models to differentiate between sentence A, sentence B, and padding.
    The embedding layer outputs an embedding for each segment type.
    """
    
    def __init__(self, embed_size=512):
        """
        :param embed_size: The dimension of the segment embeddings.
        """
        # 3 types: 0 - padding, 1 - segment A, 2 - segment B
        super(SegmentEmbedding, self).__init__(3, embed_size, padding_idx=0)

