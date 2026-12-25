"""Mô hình phân loại dữ liệu bảng. Mỗi mạng trả về một logit trên mỗi dòng."""
import torch
from torch import nn

class DiabetesMLP(nn.Module):
    def __init__(self, input_dim: int = 15, hidden_dims: tuple[int, ...] = (16, 8)):
        super().__init__()
        if not hidden_dims:
            raise ValueError("DiabetesMLP requires at least one hidden layer.")
        first_width, *remaining_widths = hidden_dims
        layers: list[nn.Module] = [nn.Linear(input_dim, first_width), nn.ReLU(), nn.Dropout(0.1)]
        previous_width = first_width
        for width in remaining_widths:
            layers.extend([nn.Linear(previous_width, width), nn.ReLU()])
            previous_width = width
        layers.append(nn.Linear(previous_width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.transform = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.transform(inputs)


class TabularResNet(nn.Module):
    def __init__(self, input_dim: int, width: int = 32, dropout: float = 0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, width),
            ResidualBlock(width, dropout), ResidualBlock(width, dropout),
            nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


class FTTransformer(nn.Module):
    """Mỗi cột số hoặc nhóm one-hot tạo một token của đặc trưng gốc."""

    def __init__(self, numeric_count: int, categorical_sizes: tuple[int, ...], token_dim: int = 16):
        super().__init__()
        self.feature_sizes = (numeric_count, *categorical_sizes)
        self.numeric_weight = nn.Parameter(torch.empty(numeric_count, token_dim))
        self.numeric_bias = nn.Parameter(torch.empty(numeric_count, token_dim))
        self.cls_token = nn.Parameter(torch.empty(1, 1, token_dim))
        bound = token_dim ** -0.5
        for parameter in (self.numeric_weight, self.numeric_bias, self.cls_token):
            nn.init.uniform_(parameter, -bound, bound)
        self.category_projections = nn.ModuleList(nn.Linear(size, token_dim) for size in categorical_sizes)
        self.blocks = nn.Sequential(*(
            nn.TransformerEncoderLayer(
                d_model=token_dim, nhead=2, dim_feedforward=2 * token_dim,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        ))
        self.head = nn.Sequential(nn.LayerNorm(token_dim), nn.ReLU(), nn.Linear(token_dim, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        numeric, *one_hot = inputs.split(self.feature_sizes, dim=-1)
        numeric_tokens = numeric.unsqueeze(-1) * self.numeric_weight + self.numeric_bias
        categorical_tokens = [projection(values).unsqueeze(1)
                              for projection, values in zip(self.category_projections, one_hot)]
        cls = self.cls_token.expand(inputs.size(0), -1, -1)
        tokens = torch.cat([cls, numeric_tokens, *categorical_tokens], dim=1)
        return self.head(self.blocks(tokens)[:, 0]).squeeze(-1)
