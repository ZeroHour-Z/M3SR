from torch import nn


class SequenceEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_size,
        dropout=0.1,
    ):
        super().__init__()
        self.token = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.dropout = nn.Dropout(p=dropout)
        self.embed_size = embed_size
        self.apply(self._init_weights)

    def forward(self, sequence):
        return self.dropout(self.token(sequence))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
