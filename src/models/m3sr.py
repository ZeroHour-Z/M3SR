import torch
from torch import nn
import pytorch_lightning as pl

from .embedding import SequenceEmbedding
from .modules.mamba_backbone import MambaBackbone


class M3SR(pl.LightningModule):

    def __init__(
        self,
        num_items: int = None,
        n_layer: int = None,
        n_b: int = None,
        d_model: int = None,
        dropout: float = 0.0,
        mamba_backbone_d_state: int = 32,
        mamba_backbone_d_conv: int = 4,
        mamba_backbone_expand: int = 2,
        mamba_input_layer_norm: bool = True,
        behavior_guided_ca: bool = True,
        guidance_behavior_code: int = None,
        ca_n_head: int = 2,
        cross_attention_before_mamba: bool = True,
        use_mamba_interest: bool = True,
        mamba_num_interests: int = 8,
        mamba_interest_d_state: int = 32,
        mamba_interest_d_conv: int = 4,
        mamba_interest_expand: int = 2,
        mamba_use_uniform_router: bool = False,
        mamba_use_mean_readout: bool = False,
        mamba_no_behavior: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_items = num_items
        self.n_b = n_b
        self.behavior_guided_ca = behavior_guided_ca
        self.guidance_behavior_code = (
            3 if guidance_behavior_code is None else guidance_behavior_code
        )
        self.cross_attention_before_mamba = cross_attention_before_mamba
        self.use_mamba_interest = use_mamba_interest

        vocab_size = num_items + 1 + n_b
        self.embedding = SequenceEmbedding(
            vocab_size=vocab_size,
            embed_size=d_model,
            dropout=dropout,
        )

        self.mamba_backbone = MambaBackbone(
            d_model=d_model,
            n_layer=n_layer,
            d_state=mamba_backbone_d_state,
            d_conv=mamba_backbone_d_conv,
            expand=mamba_backbone_expand,
            dropout=dropout,
        )
        self.mamba_input_norm = (
            nn.LayerNorm(d_model, eps=1e-12)
            if mamba_input_layer_norm else None
        )

        if self.behavior_guided_ca:
            from .modules.bgca import BehaviorGuidedCrossAttention

            self.behavior_guided_cross_attn = BehaviorGuidedCrossAttention(
                d_model=d_model,
                n_head=ca_n_head,
                n_behaviors=n_b,
                dropout=dropout,
            )
        else:
            self.behavior_guided_cross_attn = None

        if use_mamba_interest:
            from .modules.mamba_interest import BehaviorInterestMamba

            self.mamba_interest = BehaviorInterestMamba(
                d_model=d_model,
                n_behaviors=n_b,
                num_interests=mamba_num_interests,
                d_state=mamba_interest_d_state,
                d_conv=mamba_interest_d_conv,
                expand=mamba_interest_expand,
                dropout=dropout,
                use_uniform_router=mamba_use_uniform_router,
                use_mean_readout=mamba_use_mean_readout,
                mamba_no_behavior=mamba_no_behavior,
            )
        else:
            self.mamba_interest = None

    def _apply_bgca(
        self,
        hidden_states,
        behavior_ids,
        valid_mask,
        prediction_mask,
    ):
        if self.behavior_guided_cross_attn is not None:
            hidden_states = self.behavior_guided_cross_attn(
                hidden_states,
                behavior_ids,
                self.guidance_behavior_code,
                valid_mask=valid_mask,
                prediction_mask=prediction_mask,
            )
        return hidden_states

    def _encode_backbone(self, hidden_states, valid_mask):
        if self.mamba_input_norm is not None:
            hidden_states = self.mamba_input_norm(hidden_states)
        return self.mamba_backbone(hidden_states, valid_mask)

    def forward_hidden_states(
        self,
        hidden_states,
        behavior_ids,
        valid_mask=None,
        prediction_mask=None,
    ):
        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must have shape [batch, length, d_model].")
        if behavior_ids.shape != hidden_states.shape[:2]:
            raise ValueError(
                "behavior_ids must match the first two hidden-state dimensions."
            )
        if hidden_states.size(-1) != self.d_model:
            raise ValueError(
                "hidden_states.size(-1) must equal d_model={}.".format(
                    self.d_model
                )
            )
        if valid_mask is None:
            valid_mask = behavior_ids > 0
        if prediction_mask is None:
            prediction_mask = torch.zeros_like(valid_mask, dtype=torch.bool)

        if self.cross_attention_before_mamba:
            hidden_states = self._apply_bgca(
                hidden_states,
                behavior_ids,
                valid_mask,
                prediction_mask,
            )
        if self.mamba_interest is not None:
            hidden_states = self.mamba_interest(
                hidden_states,
                behavior_ids,
                valid_mask,
            )
        if not self.cross_attention_before_mamba:
            hidden_states = self._apply_bgca(
                hidden_states,
                behavior_ids,
                valid_mask,
                prediction_mask,
            )
        return hidden_states

    def forward(self, input_ids, behavior_ids):
        valid_mask = input_ids > 0
        prediction_mask = input_ids == self.num_items + 1
        hidden_states = self.embedding(input_ids)
        hidden_states = self._encode_backbone(hidden_states, valid_mask)
        return self.forward_hidden_states(
            hidden_states,
            behavior_ids,
            valid_mask=valid_mask,
            prediction_mask=prediction_mask,
        )
