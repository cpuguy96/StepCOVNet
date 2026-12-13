"""Shared 2D Convolutional LSTM layer used by DDCL placement and selection branches."""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["ConvLSTM2d"]


def _init_xavier_uniform(module: nn.Module) -> None:
    """Apply Glorot/Xavier uniform weights and zero bias to Conv2d layers."""
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConvLSTM2d(nn.Module):
    """2D Convolutional LSTM with valid spatial convolutions.

    Applies valid spatial convolution to inputs ``x_t`` and same-padded spatial
    convolution to the recurrent hidden state ``h_{t-1}``.

    Args:
        in_channels: Input channel count.
        out_channels: Output / hidden channel count.
        kernel_size: Spatial kernel ``(kh, kw)``.
        go_backwards: If True, iterate time in reverse order.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        *,
        go_backwards: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self.go_backwards = bool(go_backwards)
        self.input_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels * 4,
            kernel_size=self.kernel_size,
            padding=0,
        )
        pad_h = self.kernel_size[0] // 2
        pad_w = self.kernel_size[1] // 2
        self.recurrent_conv = nn.Conv2d(
            self.out_channels,
            self.out_channels * 4,
            kernel_size=self.kernel_size,
            padding=(pad_h, pad_w),
            bias=False,
        )
        _init_xavier_uniform(self.input_conv)
        nn.init.orthogonal_(self.recurrent_conv.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run ConvLSTM2D across ``(batch, time, channels, height, width)``.

        Args:
            inputs: Sequence of feature maps ``(B, T, C, H, W)``.

        Returns:
            Sequence of hidden maps ``(B, T, out_channels, H_out, W_out)``.
        """
        batch_size, seq_len, c_in, h_in, w_in = inputs.shape
        x_all = self.input_conv(inputs.reshape(batch_size * seq_len, c_in, h_in, w_in))
        h_out, w_out = x_all.shape[2], x_all.shape[3]
        x_all = x_all.view(batch_size, seq_len, self.out_channels * 4, h_out, w_out)
        steps = range(seq_len - 1, -1, -1) if self.go_backwards else range(seq_len)
        h_state = x_all.new_zeros((batch_size, self.out_channels, h_out, w_out))
        c_state = x_all.new_zeros((batch_size, self.out_channels, h_out, w_out))
        outputs: list[torch.Tensor] = []
        for t_idx in steps:
            gates = x_all[:, t_idx] + self.recurrent_conv(h_state)
            i_gate, f_gate, c_cand, o_gate = gates.chunk(4, dim=1)
            c_state = torch.sigmoid(f_gate) * c_state + torch.sigmoid(
                i_gate
            ) * torch.tanh(c_cand)
            h_state = torch.sigmoid(o_gate) * torch.tanh(c_state)
            outputs.append(h_state)
        return torch.stack(outputs, dim=1)
