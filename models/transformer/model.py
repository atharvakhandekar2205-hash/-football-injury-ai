import torch
import torch.nn as nn


class WorkloadTransformer(nn.Module):

    def __init__(
        self,
        input_size=13,
        sequence_length=7,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.2
    ):

        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(
                "d_model must be divisible by nhead"
            )

        # Project input features into Transformer dimension.
        self.input_projection = nn.Linear(
            input_size,
            d_model
        )

        # Learnable positional embeddings.
        self.positional_embedding = nn.Parameter(
            torch.zeros(1, sequence_length, d_model)
        )

        nn.init.normal_(
            self.positional_embedding,
            mean=0.0,
            std=0.02
        )

        # Transformer encoder layer.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.layer_norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

        # Regression output.
        self.regression_head = nn.Linear(
            d_model,
            1
        )

    def forward(self, x):

        # x: (batch, sequence_length, input_size)

        x = self.input_projection(x)

        x = x + self.positional_embedding

        x = self.transformer_encoder(x)

        # Use the final historical observation representation.
        x = x[:, -1, :]

        x = self.layer_norm(x)

        x = self.dropout(x)

        prediction = self.regression_head(x)

        return prediction.squeeze(-1)
