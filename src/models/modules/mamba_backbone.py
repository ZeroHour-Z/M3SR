import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
except ImportError as exc:
    raise ImportError(
        "MambaBackbone requires mamba_ssm. "
        "Install it with `pip install mamba-ssm` in the active environment."
    ) from exc


class FeedForward(nn.Module):

    def __init__(self, d_model, inner_size, dropout=0.2):
        super().__init__()
        self.w_1 = nn.Linear(d_model, inner_size)
        self.w_2 = nn.Linear(inner_size, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def forward(self, x):
        h = self.w_1(x)
        h = self.activation(h)
        h = self.dropout(h)
        h = self.w_2(h)
        h = self.dropout(h)
        h = self.LayerNorm(h + x)
        return h


class MambaLayer(nn.Module):

    def __init__(self, d_model, d_state, d_conv, expand, dropout, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)
        self.ffn = FeedForward(d_model=d_model, inner_size=d_model * 4, dropout=dropout)

    def forward(self, x):
        h = self.mamba(x)
        if self.num_layers == 1:
            h = self.LayerNorm(self.dropout(h))
        else:
            h = self.LayerNorm(self.dropout(h) + x)
        h = self.ffn(h)
        return h


class MambaBackbone(nn.Module):

    def __init__(self, d_model, n_layer, d_state=16, d_conv=4, expand=2,
                 dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.layers = nn.ModuleList([
            MambaLayer(d_model=d_model, d_state=d_state, d_conv=d_conv,
                       expand=expand, dropout=dropout, num_layers=n_layer)
            for _ in range(n_layer)
        ])

    def forward(self, x, valid_mask=None):
        if x.dim() != 3:
            raise ValueError("MambaBackbone expects x with shape [B, T, D].")
        mask = valid_mask.to(dtype=x.dtype).unsqueeze(-1) if valid_mask is not None else None
        for layer in self.layers:
            x = layer(x)
            if mask is not None:
                x = x * mask
        return x
