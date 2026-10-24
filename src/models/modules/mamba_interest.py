import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
except ImportError as exc:
    raise ImportError(
        "BehaviorInterestMamba requires mamba_ssm. "
        "Install it with `pip install mamba-ssm` in the active environment."
    ) from exc


class BehaviorInterestMamba(nn.Module):

    def __init__(
        self,
        d_model,
        n_behaviors,
        num_interests=4,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
        use_uniform_router: bool = False,
        use_mean_readout: bool = False,
        mamba_no_behavior: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_behaviors = n_behaviors
        self.num_interests = num_interests
        self.use_uniform_router = use_uniform_router
        self.use_mean_readout = use_mean_readout
        self.mamba_no_behavior = mamba_no_behavior

        self.behavior_embedding = nn.Embedding(n_behaviors + 1, d_model, padding_idx=0)
        self.slot_embedding = nn.Parameter(torch.empty(num_interests, d_model))

        self.router = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.readout = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.alpha = nn.Parameter(torch.tensor(0.0))

        self.apply(self._init_weights)
        nn.init.normal_(self.slot_embedding, mean=0.0, std=0.02)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, x, b_seq, valid_mask=None):
        if x.dim() != 3:
            raise ValueError("BehaviorInterestMamba expects x with shape [B, T, D].")
        if b_seq.dim() != 2:
            raise ValueError("BehaviorInterestMamba expects b_seq with shape [B, T].")
        if b_seq.shape != x.shape[:2]:
            raise ValueError(
                "BehaviorInterestMamba expects b_seq.shape to equal x.shape[:2]."
            )

        if valid_mask is None:
            valid_mask = b_seq > 0
        if valid_mask.dim() != 2:
            raise ValueError(
                "BehaviorInterestMamba expects valid_mask with shape [B, T] "
                "for valid items, not a transformer attention mask."
            )
        if valid_mask.shape != x.shape[:2]:
            raise ValueError(
                "BehaviorInterestMamba expects valid_mask.shape to equal x.shape[:2]."
            )

        B, T, D = x.shape
        if D != self.d_model:
            raise ValueError(
                "BehaviorInterestMamba expects x.size(-1) to equal self.d_model."
            )
        K = self.num_interests
        mask = valid_mask.unsqueeze(-1).to(dtype=x.dtype)

        b_emb = self.behavior_embedding(b_seq)
        if self.mamba_no_behavior:
            b_emb = torch.zeros_like(b_emb)
        slots = self.slot_embedding.view(1, 1, K, D)

        x_exp = x.unsqueeze(2).expand(B, T, K, D)
        b_exp = b_emb.unsqueeze(2).expand(B, T, K, D)
        slot_exp = slots.expand(B, T, K, D)

        if self.use_uniform_router:
            router_weights = torch.full(
                (B, T, K),
                1.0 / K,
                device=x.device,
                dtype=x.dtype,
            )
            router_weights = router_weights * valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        else:
            router_input = torch.cat([x_exp, b_exp, slot_exp], dim=-1)
            router_logits = self.router(router_input).squeeze(-1)
            router_weights = torch.softmax(router_logits, dim=-1)
            router_weights = router_weights * valid_mask.unsqueeze(-1).to(dtype=x.dtype)

        x_slot = router_weights.unsqueeze(-1) * x_exp
        x_slot = x_slot.permute(0, 2, 1, 3).contiguous()
        x_slot = x_slot + self.slot_embedding.view(1, K, 1, D)
        x_slot = x_slot * mask.unsqueeze(1)

        mamba_in = x_slot.reshape(B * K, T, D)
        mamba_out = self.mamba(mamba_in)
        interest_states = mamba_out.reshape(B, K, T, D)
        interest_states = interest_states * mask.unsqueeze(1)

        interest_states_t = interest_states.permute(0, 2, 1, 3).contiguous()
        if self.use_mean_readout:
            interest_context = interest_states_t.mean(dim=2)
        else:
            readout_input = torch.cat([x_exp, b_exp, interest_states_t], dim=-1)
            readout_logits = self.readout(readout_input).squeeze(-1)
            readout_weights = torch.softmax(readout_logits, dim=-1)
            readout_weights = readout_weights * valid_mask.unsqueeze(-1).to(dtype=x.dtype)
            interest_context = (readout_weights.unsqueeze(-1) * interest_states_t).sum(dim=2)
        interest_context = self.norm(interest_context)
        interest_context = interest_context * mask
        return x + self.alpha * self.dropout(interest_context)
