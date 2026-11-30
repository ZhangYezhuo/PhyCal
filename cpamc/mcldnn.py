"""MCLDNN: A Spatiotemporal Multi-Channel Learning Framework for Automatic Modulation Recognition
(J. Xu, C. Luo, G. Parr, and Y. Luo, IEEE Wireless Communications Letters, vol. 9, no. 10, pp. 1629-1632, Oct. 2020).

Length-agnostic PyTorch implementation supporting both L=128 (RML22, MIGOU-MOD) and native L=1024 (Belousov & Ronkin Multipath OTA)
while remaining 100% deterministic under torch.use_deterministic_algorithms(True).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class MCLDNN(nn.Module):
    """Spatiotemporal Multi-Channel Learning Deep Neural Network (Xu et al., IEEE WCL 2020).

    Architecture:
      1) Multi-channel spatial extraction:
         - Conv1_IQ (2D IQ joint branch): Conv2d(1, 50, kernel=(2, 8)) with asymmetric 'same' padding -> (B, 50, 2, L)
         - Conv2_I  (1D I-channel branch): Conv1d(1, 50, kernel=8) with causal padding 7 -> (B, 50, L)
         - Conv3_Q  (1D Q-channel branch): Conv1d(1, 50, kernel=8) with causal padding 7 -> (B, 50, L)
         - Conv4    (I/Q stacked fusion):  Conv2d(50, 50, kernel=(1, 8)) with 'same' time padding -> (B, 50, 2, L)
         - Conv5    (Concatenated 100-ch): Conv2d(100, 100, kernel=(2, 5), valid) -> (B, 100, 1, L-4)
      2) Temporal extraction:
         - 2-layer LSTM(input_size=100, hidden_size=128, batch_first=True), followed by temporal pooling
           (last hidden state + mean pooling residual for stable gradient flow at both L=128 and L=1024).
      3) Classification head:
         - FC1(128 -> 128, SELU, Dropout) -> FC2(128 -> 128, SELU, Dropout) -> penultimate 128-d embedding
         - Linear(128 -> classes)
    """

    def __init__(self, classes: int, length: int = 128, dropout: float = 0.5):
        super().__init__()
        self.classes = int(classes)
        self.length = int(length)
        self.embedding_dim = 128

        # Branch A: 2D joint I/Q spatial convolution (kernel 2x8, 'same' padded to (2, L))
        self.conv1_iq = nn.Conv2d(1, 50, kernel_size=(2, 8), bias=False)
        self.bn1_iq = nn.BatchNorm2d(50)

        # Branch B & C: Separate 1D I and Q causal convolutions (kernel 8, causal pad 7 -> length L)
        self.conv2_i = nn.Conv1d(1, 50, kernel_size=8, bias=False)
        self.bn2_i = nn.BatchNorm1d(50)
        self.conv3_q = nn.Conv1d(1, 50, kernel_size=8, bias=False)
        self.bn3_q = nn.BatchNorm1d(50)

        # Fuse separate I and Q feature maps (stacked along height=2) with 1x8 conv
        self.conv4_fuse = nn.Conv2d(50, 50, kernel_size=(1, 8), bias=False)
        self.bn4_fuse = nn.BatchNorm2d(50)

        # Integrate 50-ch joint + 50-ch separate -> 100-ch, collapse height=2 with valid (2, 5) conv
        self.conv5_all = nn.Conv2d(100, 100, kernel_size=(2, 5), bias=False)
        self.bn5_all = nn.BatchNorm2d(100)

        # Temporal 2-layer LSTM (100 -> 128 -> 128)
        self.lstm = nn.LSTM(
            input_size=100,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
        )

        # SELU dense layers producing 128-d penultimate embedding
        self.fc1 = nn.Sequential(
            nn.Linear(128, 128),
            nn.SELU(inplace=True),
            nn.Dropout(p=float(dropout)),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.SELU(inplace=True),
            nn.Dropout(p=float(dropout)),
        )
        self.classifier = nn.Linear(128, int(classes))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                if m is not self.classifier:
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='linear')
                else:
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.zeros_(param.data)
                        # Forget-gate bias = 1.0 for stable long-sequence gradient flow (L=128 and L=1024)
                        n = param.size(0)
                        param.data[n // 4:n // 2].fill_(1.0)

    @staticmethod
    def _conv2d_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Exact deterministic 2D convolution via unfold + cuBLAS GEMM (avoids cuDNN non-multiple-of-8 fallback)."""
        b, c_in, h_in, w_in = x.shape
        c_out, _, kh, kw = weight.shape
        h_out = h_in - kh + 1
        w_out = w_in - kw + 1
        # cols: (B, C_in * kh * kw, h_out * w_out)
        cols = F.unfold(x, kernel_size=(kh, kw))
        out = torch.matmul(weight.reshape(c_out, -1), cols)
        return out.reshape(b, c_out, h_out, w_out)

    @staticmethod
    def _conv1d_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Exact deterministic 1D convolution via unfold + cuBLAS GEMM."""
        b, c_in, l_in = x.shape
        c_out, _, k = weight.shape
        # u: (B, c_in, l_out, k) -> (B, l_out, c_in * k)
        u = x.unfold(2, k, 1).permute(0, 2, 1, 3).reshape(b, -1, c_in * k)
        out = torch.matmul(u, weight.reshape(c_out, -1).t())
        return out.transpose(1, 2).contiguous()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return 128-d penultimate feature vector from input I/Q tensor (B, 2, L)."""
        # 1) Joint 2D I/Q branch: pad (left=3, right=4, top=0, bottom=1) for exact (2, L) output
        x_2d = F.pad(x.unsqueeze(1), (3, 4, 0, 1))
        f_iq = F.relu(self.bn1_iq(self._conv2d_gemm(x_2d, self.conv1_iq.weight)), inplace=True)  # (B, 50, 2, L)

        # 2) Separate 1D I and Q branches with causal left-padding 7
        x_i = F.pad(x[:, 0:1, :], (7, 0))
        x_q = F.pad(x[:, 1:2, :], (7, 0))
        f_i = F.relu(self.bn2_i(self._conv1d_gemm(x_i, self.conv2_i.weight)), inplace=True)      # (B, 50, L)
        f_q = F.relu(self.bn3_q(self._conv1d_gemm(x_q, self.conv3_q.weight)), inplace=True)      # (B, 50, L)

        # Stack along I/Q height dimension -> (B, 50, 2, L), then fuse with (1, 8) conv
        f_sep = torch.stack((f_i, f_q), dim=2)
        f_sep = F.pad(f_sep, (3, 4, 0, 0))
        f_sep = F.relu(self.bn4_fuse(self._conv2d_gemm(f_sep, self.conv4_fuse.weight)), inplace=True)  # (B, 50, 2, L)

        # 3) Concatenate multi-channel spatial features -> (B, 100, 2, L) and collapse I/Q height -> (B, 100, 1, L-4)
        f_cat = torch.cat((f_iq, f_sep), dim=1)
        f_spatial = F.relu(self.bn5_all(self._conv2d_gemm(f_cat, self.conv5_all.weight)), inplace=True).squeeze(2)  # (B, 100, L-4)

        # For native L=1024, stride-4 avg-pool before LSTM to match effective symbol temporal horizon (~255 steps)
        # while keeping L=128 at full 124-step resolution.
        if f_spatial.shape[-1] > 256:
            f_spatial = F.avg_pool1d(f_spatial, kernel_size=4, stride=4)

        # 4) Temporal 2-layer LSTM: (B, T, 100) -> (B, T, 128)
        seq = f_spatial.transpose(1, 2).contiguous()
        lstm_out, _ = self.lstm(seq)
        # Combine final temporal state and sequence mean for robust long/short frame representation
        temporal_feat = 0.5 * (lstm_out[:, -1, :] + lstm_out.mean(dim=1))

        # 5) Penultimate SELU FC layers -> (B, 128)
        h = self.fc1(temporal_feat)
        h = self.fc2(h)
        return h

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, feat_128)."""
        h = self.forward_features(x)
        z = self.classifier(h)
        return z, h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


def mcldnn_forward(model: MCLDNN, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified (logits, feat_128) forward pass through MCLDNN."""
    return model.forward_with_features(x)


def load_mcldnn(checkpoint: Path, classes: int, length: int, device: str) -> MCLDNN:
    model = MCLDNN(int(classes), int(length)).to(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved['model'])
    model.eval()
    return model


def infer_mcldnn(
    model: MCLDNN,
    x: np.ndarray,
    device: str,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic float32 inference returning (logits, feat_128)."""
    model.eval()
    zs, hs = [], []
    with torch.inference_mode():
        for offset in range(0, len(x), int(batch_size)):
            tensor = torch.from_numpy(
                np.ascontiguousarray(x[offset:offset + int(batch_size)], dtype=np.float32)
            ).to(device)
            z, h = mcldnn_forward(model, tensor)
            zs.append(z.float().cpu().numpy())
            hs.append(h.float().cpu().numpy())
    logits = np.concatenate(zs, axis=0)
    feats = np.concatenate(hs, axis=0)
    if not np.isfinite(logits).all() or not np.isfinite(feats).all():
        raise FloatingPointError('Nonfinite MCLDNN inference output')
    return logits, feats
