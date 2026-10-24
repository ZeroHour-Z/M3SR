import torch
import torch.nn as nn


class BehaviorGuidedCrossAttention(nn.Module):
    def __init__(self, d_model, n_head, n_behaviors, dropout=0.1):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if n_behaviors < 1:
            raise ValueError("n_behaviors must be positive")

        self.d_model = d_model
        self.n_behaviors = n_behaviors
        self.d_k = d_model // n_head
        self.h = n_head

        self.behavior_embedding = nn.Embedding(
            n_behaviors + 1, d_model, padding_idx=0
        )
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)
        self.input_norm = nn.LayerNorm(d_model)
        self.query_norm = nn.LayerNorm(d_model)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        x,
        b_seq,
        guidance_behavior_code,
        valid_mask=None,
        prediction_mask=None,
    ):
        if x.dim() != 3:
            raise ValueError(f"x must have shape [B, T, D], got {tuple(x.shape)}")
        if b_seq.dim() != 2 or b_seq.shape != x.shape[:2]:
            raise ValueError(
                "b_seq must have shape [B, T] matching x, "
                f"got {tuple(b_seq.shape)} for x {tuple(x.shape)}"
            )
        if x.size(-1) != self.d_model:
            raise ValueError(
                f"x feature size must be {self.d_model}, got {x.size(-1)}"
            )
        if not 1 <= guidance_behavior_code <= self.n_behaviors:
            raise ValueError(
                "guidance_behavior_code must be in "
                f"[1, {self.n_behaviors}], got {guidance_behavior_code}"
            )

        B, T, D = x.shape
        if valid_mask is None:
            valid_mask = b_seq > 0
        if prediction_mask is None:
            prediction_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        if valid_mask.shape != (B, T):
            raise ValueError(
                f"valid_mask must have shape {(B, T)}, got {tuple(valid_mask.shape)}"
            )
        if prediction_mask.shape != (B, T):
            raise ValueError(
                "prediction_mask must have shape "
                f"{(B, T)}, got {tuple(prediction_mask.shape)}"
            )

        valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
        prediction_mask = prediction_mask.to(device=x.device, dtype=torch.bool)
        history_mask = valid_mask & ~prediction_mask
        target_history_mask = history_mask & (b_seq == guidance_behavior_code)

        x_norm = self.input_norm(x)


        target_weights = target_history_mask.unsqueeze(-1).to(dtype=x.dtype)
        target_sum = (x_norm * target_weights).sum(dim=1)
        target_count = target_weights.sum(dim=1).clamp_min(1.0)
        target_preference = target_sum / target_count
        target_code = torch.full(
            (B,), guidance_behavior_code, device=x.device, dtype=torch.long
        )
        guidance_query = self.query_norm(
            self.behavior_embedding(target_code) + target_preference
        )

        Q = self.W_q(guidance_query).unsqueeze(1)
        K = self.W_k(x_norm)
        V = self.W_v(x_norm)

        Q = Q.view(B, 1, self.h, self.d_k).transpose(1, 2)
        K = K.view(B, T, self.h, self.d_k).transpose(1, 2)
        V = V.view(B, T, self.h, self.d_k).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        key_mask = history_mask.unsqueeze(1).unsqueeze(2)
        attn = attn.masked_fill(~key_mask, torch.finfo(attn.dtype).min)
        attn = torch.softmax(attn, dim=-1)
        attn = attn * key_mask.to(dtype=attn.dtype)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(attn.dtype).eps
        )
        attn = self.dropout(attn)

        refined = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, 1, D)
        refined = self.fc(refined)

        gate_signal = refined.expand(-1, T, -1)
        gate_input = torch.cat([x, gate_signal], dim=-1)
        gates = torch.sigmoid(self.gate(gate_input))

        output = x + gates * refined * valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        return output
