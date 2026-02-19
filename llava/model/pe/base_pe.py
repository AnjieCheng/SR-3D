import math
import re
import warnings

import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel


class PEConfig(PretrainedConfig):
    model_type = "spatial_pe"

    def __init__(self, pe_type: str = None, **kwargs):
        super().__init__()
        self.pe_type = pe_type


class RotaryPositionEncoding(nn.Module):
    def __init__(self, feature_dim, pe_type="Rotary1D"):
        super().__init__()

        self.feature_dim = feature_dim
        self.pe_type = pe_type

    @staticmethod
    def embed_rotary(x, cos, sin):
        x2 = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).reshape_as(x).contiguous()
        x = x * cos + x2 * sin
        return x

    def forward(self, x_position):
        bsize, npoint = x_position.shape
        div_term = torch.exp(
            torch.arange(0, self.feature_dim, 2, dtype=torch.float, device=x_position.device)
            * (-math.log(10000.0) / (self.feature_dim))
        )
        div_term = div_term.view(1, 1, -1)  # [1, 1, d]

        sinx = torch.sin(x_position * div_term)  # [B, N, d]
        cosx = torch.cos(x_position * div_term)

        sin_pos, cos_pos = map(lambda feat: torch.stack([feat, feat], dim=-1).view(bsize, npoint, -1), [sinx, cosx])
        position_code = torch.stack([cos_pos, sin_pos], dim=-1)

        if position_code.requires_grad:
            position_code = position_code.detach()

        return position_code


class RotaryPositionEncoding3D(RotaryPositionEncoding):
    def __init__(self, feature_dim, pe_type="Rotary3D"):
        super().__init__(feature_dim, pe_type)

    @torch.no_grad()
    def forward(self, XYZ):
        """
        @param XYZ: [B,N,3]
        @return:
        """
        bsize, npoint, _ = XYZ.shape
        x_position, y_position, z_position = XYZ[..., 0:1], XYZ[..., 1:2], XYZ[..., 2:3]
        div_term = torch.exp(
            torch.arange(0, self.feature_dim // 3, 2, dtype=torch.float, device=XYZ.device)
            * (-math.log(10000.0) / (self.feature_dim // 3))
        )
        div_term = div_term.view(1, 1, -1)  # [1, 1, d//6]

        sinx = torch.sin(x_position * div_term)  # [B, N, d//6]
        cosx = torch.cos(x_position * div_term)
        siny = torch.sin(y_position * div_term)
        cosy = torch.cos(y_position * div_term)
        sinz = torch.sin(z_position * div_term)
        cosz = torch.cos(z_position * div_term)

        sinx, cosx, siny, cosy, sinz, cosz = map(
            lambda feat: torch.stack([feat, feat], -1).view(bsize, npoint, -1), [sinx, cosx, siny, cosy, sinz, cosz]
        )

        position_code = torch.stack(
            [torch.cat([cosx, cosy, cosz], dim=-1), torch.cat([sinx, siny, sinz], dim=-1)], dim=-1  # cos_pos  # sin_pos
        )

        if position_code.requires_grad:
            position_code = position_code.detach()

        return position_code


class PositionEmbeddingLearnedMLP(nn.Module):
    """Absolute pos embedding, learned."""

    def __init__(self, feature_dim=288, dim=3):
        super().__init__()
        self.position_embedding_head = nn.Sequential(
            nn.Linear(dim, feature_dim), nn.LayerNorm(feature_dim), nn.ReLU(), nn.Linear(feature_dim, feature_dim)
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, xyz):
        """Forward pass, xyz is (B, N, 3or6), output (B, N, F)."""
        shape_len = len(xyz.shape)
        if shape_len == 5:
            B, V, H, W, _ = xyz.shape
            xyz = xyz.flatten(1, 3)
        elif shape_len == 3 or shape_len == 2:
            xyz = xyz
        else:
            raise ValueError("xyz should be 2, 3 or 5 dimensional")
        position_embedding = self.position_embedding_head(xyz)
        if shape_len == 5:
            return position_embedding.reshape(B, V, H, W, -1)
        else:
            return position_embedding


class Abs3DPositionEmbeddingMLP(nn.Module):
    """Absolute pos embedding, learned.
    https://github.com/kwea123/nerf_pl/blob/52aeb387da64a9ad9a0f914ea9b049ffc598b20c/models/nerf.py#L4
    """

    def __init__(self, feature_dim=768, in_channels=3, n_freqs=8, logscale=True):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_freqs = n_freqs
        self.freq_out_channels = in_channels * (2 * n_freqs + 1)
        if logscale:
            freq_bands = 2 ** torch.linspace(0, n_freqs - 1, n_freqs)
        else:
            freq_bands = torch.linspace(1, 2 ** (n_freqs - 1), n_freqs)

        center = torch.tensor([0.0, 0.0, 2.0]).repeat(in_channels // 3)
        self.register_buffer("freq_bands", freq_bands, persistent=False)
        self.register_buffer("center", center, persistent=False)

        self.position_embedding_head = nn.Sequential(
            nn.Linear(self.freq_out_channels, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        """init with small weights to maintain stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.01)

    @torch.no_grad()
    def frequency_encoding(self, xyz):
        r"""
        Embeds x to (x, sin(2^k x), cos(2^k x), ...)
        Different from the paper, "x" is also in the output
        See https://github.com/bmild/nerf/issues/12
        x \in [-2, 2]
        y \in [-2, 2]
        z \in [0., 4]
        Inputs:
            x: (b n m)
        Outputs:
            out: (b n o)
        """
        xyz_n = ((xyz - self.center) / 2.0).to(self.freq_bands.dtype)
        xyz_feq = xyz_n.unsqueeze(-1) * self.freq_bands  # (b n m 1)
        sin_xyz, cos_xyz = torch.sin(xyz_feq), torch.cos(xyz_feq)  # (b n m nf)
        encoding = torch.cat([xyz_n.unsqueeze(-1), sin_xyz, cos_xyz], -1).reshape(*xyz.shape[:2], -1)
        return encoding

    def forward(self, xyz):
        """Forward pass, xyz is (B, N, 3or6), output (B, N, F)."""
        # TODO: encoding with 3D position
        freq_encoding = self.frequency_encoding(xyz)
        position_embedding = self.position_embedding_head(freq_encoding)
        return position_embedding

    def mask_forward(self, xyz, mask):
        """Forward pass, xyz is (B, N, 3or6), mask [B], output (B, N, F)."""
        B, N, _ = xyz.shape

        # Determine which samples are valid.
        valid_indices = [i for i, m in enumerate(mask) if m is not None and m.sum().item() != 0]
        invalid_indices = [i for i in range(B) if i not in valid_indices]

        # Compute dummy position embedding once, to use for all invalid samples.
        dummy_xyz = xyz.new_zeros((1, N, xyz.shape[-1]))
        dummy_freq_encoding = self.frequency_encoding(dummy_xyz)
        dummy_position_embedding = self.position_embedding_head(dummy_freq_encoding) * 0  # shape: (1, N, F)

        # If there are no valid samples, use the dummy embedding for the entire batch.
        if len(valid_indices) == 0:
            warnings.warn("All items in mask are None or empty; using dummy forward pass for all samples.")
            return dummy_position_embedding.expand(B, N, -1)

        # Process valid samples normally.
        xyz_valid = xyz[valid_indices]  # shape: (len(valid_indices), N, 3or6)
        freq_encoding_valid = self.frequency_encoding(xyz_valid)
        position_embedding_valid = self.position_embedding_head(
            freq_encoding_valid
        )  # shape: (len(valid_indices), N, F)

        output = dummy_position_embedding.expand(B, N, -1).clone()

        # Overwrite the output for valid samples with their computed embeddings.
        for j, idx in enumerate(valid_indices):
            output[idx] = position_embedding_valid[j]

        # (Optional) Log or warn if some samples are using dummy embeddings.
        if len(invalid_indices) > 0:
            warnings.warn(
                f"{len(invalid_indices)} out of {B} samples are invalid; using dummy embeddings for those samples."
            )

        return output


class Abs3DPositionEmbeddingMLPFixed(nn.Module):
    """Absolute pos embedding, learned.
    https://github.com/kwea123/nerf_pl/blob/52aeb387da64a9ad9a0f914ea9b049ffc598b20c/models/nerf.py#L4
    """

    def __init__(self, feature_dim=768, in_channels=3, n_freqs=8, logscale=True):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_freqs = n_freqs
        self.freq_out_channels = in_channels * (2 * n_freqs + 1)
        if logscale:
            freq_bands = 2 ** torch.linspace(0, n_freqs - 1, n_freqs)
        else:
            freq_bands = torch.linspace(1, 2 ** (n_freqs - 1), n_freqs)

        self.register_buffer("freq_bands", freq_bands, persistent=False)

        self.position_embedding_head = nn.Sequential(
            nn.Linear(self.freq_out_channels, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        """init with small weights to maintain stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.001)

    def frequency_encoding(self, xyz):
        r"""
        Inputs:
            x: (b n m)
        Outputs:
            out: (b n o)
        """
        xyz_n = (xyz).to(self.freq_bands.dtype)
        xyz_feq = xyz_n.unsqueeze(-1) * self.freq_bands  # (b n m 1)
        sin_xyz, cos_xyz = torch.sin(xyz_feq), torch.cos(xyz_feq)  # (b n m nf)
        encoding = torch.cat([xyz_n.unsqueeze(-1), sin_xyz, cos_xyz], -1).reshape(*xyz.shape[:2], -1)
        return encoding

    def forward(self, xyz):
        """Forward pass, xyz is (B, N, 3or6), output (B, N, F)."""
        # TODO: encoding with 3D position
        freq_encoding = self.frequency_encoding(xyz)
        position_embedding = self.position_embedding_head(freq_encoding)
        return position_embedding


class Abs3DPositionEmbedding(nn.Module):
    """Absolute pos embedding, learned.
    https://github.com/kwea123/nerf_pl/blob/52aeb387da64a9ad9a0f914ea9b049ffc598b20c/models/nerf.py#L4
    """

    def __init__(self, in_channels=3, n_freqs=8, logscale=True):
        super().__init__()
        self.n_freqs = n_freqs
        self.freq_out_channels = in_channels * (2 * n_freqs + 1)
        if logscale:
            freq_bands = 2 ** torch.linspace(0, n_freqs - 1, n_freqs)
        else:
            freq_bands = torch.linspace(1, 2 ** (n_freqs - 1), n_freqs)

        self.register_buffer("freq_bands", freq_bands, persistent=False)

    @torch.no_grad()
    def frequency_encoding(self, xyz):
        r"""
        Embeds x to (x, sin(2^k x), cos(2^k x), ...)
        Different from the paper, "x" is also in the output
        See https://github.com/bmild/nerf/issues/12
        x \in [-2, 2]
        y \in [-2, 2]
        z \in [0., 4]
        Inputs:
            x: (b n m)
        Outputs:
            out: (b n o)
        """
        xyz_n = xyz.to(self.freq_bands.dtype)
        xyz_feq = xyz_n.unsqueeze(-1) * self.freq_bands  # (b n m 1)
        sin_xyz, cos_xyz = torch.sin(xyz_feq), torch.cos(xyz_feq)  # (b n m nf)
        encoding = torch.cat([xyz_n.unsqueeze(-1), sin_xyz, cos_xyz], -1).reshape(*xyz.shape[:2], -1)
        return encoding

    def forward(self, xyz):
        """Forward pass, xyz is (B, N, 3or6), output (B, N, F)."""
        # TODO: encoding with 3D position
        freq_encoding = self.frequency_encoding(xyz)
        return freq_encoding


class PE(PreTrainedModel):
    config_class = PEConfig

    def __init__(self, pe_cfg: PEConfig, config: PretrainedConfig):
        super().__init__(pe_cfg)
        pe_type = pe_cfg.pe_type
        self.pe_type = pe_type

        if config.dynamic_s2 and config.image_aspect_ratio == "dynamic_s2":
            feature_dim = config.mm_hidden_size // 3  #  quick fix for block size 3
        else:
            feature_dim = config.mm_hidden_size

        if pe_type == "rope":
            self.layers = RotaryPositionEncoding3D(feature_dim)
        elif pe_type == "mlp":
            self.layers = PositionEmbeddingLearnedMLP(feature_dim)
        elif pe_type == "abs_mlp":
            self.layers = Abs3DPositionEmbeddingMLP(feature_dim)
        elif pe_type == "abs":
            self.layers = Abs3DPositionEmbedding()
        elif pe_type == "abs_fast":
            self.layers = Abs3DPositionEmbeddingMLPFixed(feature_dim)
        else:
            raise ValueError(f"Invalid PE type: {pe_type}")

    def forward(self, x, *args, **kwargs):
        return self.layers(x)

    def mask_forward(self, x, mask, *args, **kwargs):
        return self.layers.mask_forward(x, mask)
