import torch
import torch.nn as nn
from .single import Attention


class MultiHeadedAttention(nn.Module):
    """
    Multi-head attention mechanism as used in transformers.
    """

    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0, f"d_model ({d_model}) must be divisible by h ({h})"
        
        self.d_k = d_model // h
        self.h = h

        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = nn.Linear(d_model, d_model)
        self.attention = Attention()

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value):
        assert query.size(-1) == self.h * self.d_k, \
            f"[ERROR] Expected query dim {self.h * self.d_k}, got {query.size(-1)}"

        batch_size = query.size(0)

        # === DEBUG: Check input tensor stats ===
        # print(">>> [DEBUG] MultiHeadedAttention.forward()")
        # print(f"query shape: {query.shape}")
        # print(f"key shape: {key.shape}")
        # print(f"value shape: {value.shape}")
        # print(f"query device: {query.device}")
        # print(f"NaNs in query: {torch.isnan(query).any()}")
        # print(f"Infs in query: {torch.isinf(query).any()}")

        try:
            # print("[DEBUG] Entering linear projection")
            # print("Linear layers:", [l.weight.shape for l in self.linear_layers])
            # print("Input shapes:", query.shape, key.shape, value.shape)

            projected = []

            def check_tensor(tensor, name):
                print(f"{name} - min: {tensor.min().item()}, max: {tensor.max().item()}, mean: {tensor.mean().item()}")
                if torch.isnan(tensor).any():
                    print(f"[ERROR] NaNs detected in {name}")
                if torch.isinf(tensor).any():
                    print(f"[ERROR] Infs detected in {name}")

            # check_tensor(query, "query before proj")

            # Clamp to prevent Inf/NaN issues
            query = torch.clamp(query, -1e4, 1e4)
            key = torch.clamp(key, -1e4, 1e4)
            value = torch.clamp(value, -1e4, 1e4)

            for l, x, name in zip(self.linear_layers, (query, key, value), ("query", "key", "value")):
                x = x.to(dtype=torch.float32).contiguous()
                proj = l(x)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                proj = proj.contiguous()
                seq_len = proj.size(1)
                assert proj.size(2) == self.h * self.d_k, \
                    f"[ERROR] proj.size(2) = {proj.size(2)} not equal to h * d_k = {self.h} * {self.d_k} = {self.h * self.d_k}"

                tensor = proj.view(batch_size, seq_len, self.h, self.d_k).transpose(1, 2)

                if torch.isnan(tensor).any():
                    print(f"[ERROR] NaN detected in projected {name}")
                if torch.isinf(tensor).any():
                    print(f"[ERROR] Inf detected in projected {name}")

                projected.append(tensor)

            query, key, value = projected

        except Exception as e:
            print("[ERROR] Failed during linear projection or reshape")
            print("Exception:", e)
            raise e

        # print(f"query (after proj) shape: {query.shape}")

        try:
            x, attn = self.attention(query, key, value, dropout=self.dropout)
        except Exception as e:
            print("[ERROR] Failed during attention computation")
            print("Exception:", e)
            raise e

        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.output_linear(x)

