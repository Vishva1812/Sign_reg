import torch
import torch.nn as nn
import torch.nn.functional as F


class STGCNBlock(nn.Module):
    """ST-GCN block with residual connection."""
    def __init__(self, in_channels, out_channels):
        super(STGCNBlock, self).__init__()
        self.conv     = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding=(1, 0))
        self.bn       = nn.BatchNorm2d(out_channels)
        # 1×1 residual projection when channel dims differ
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))

    def forward(self, x):
        res = self.residual(x)
        x   = F.relu(self.bn(self.conv(x)))
        return x + res


class Attention(nn.Module):
    """Additive attention over time steps."""
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out):
        # lstm_out: (N, T, hidden)
        scores  = self.attn(lstm_out)           # (N, T, 1)
        weights = torch.softmax(scores, dim=1)  # (N, T, 1)
        context = (lstm_out * weights).sum(dim=1)  # (N, hidden)
        return context


class STGCN_LSTM(nn.Module):
    def __init__(self, num_classes, num_joints, in_channels=3):
        super(STGCN_LSTM, self).__init__()
        self.stgcn1 = STGCNBlock(in_channels, 64)
        self.stgcn2 = STGCNBlock(64, 128)
        self.stgcn3 = STGCNBlock(128, 256)

        lstm_input = 256 * num_joints   # 256 channels × 75 joints = 19200
        self.lstm  = nn.LSTM(
            lstm_input,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )

        self.attention  = Attention(512)   # bidirectional → 256*2 = 512
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stgcn1(x)
        x = self.stgcn2(x)
        x = self.stgcn3(x)

        N, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()  # (N, T, C, V)
        x = x.view(N, T, C * V)                  # (N, T, C*V)

        x, _ = self.lstm(x)                       # (N, T, 512)
        x     = self.attention(x)                 # (N, 512)
        return self.classifier(x)
