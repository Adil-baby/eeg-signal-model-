import torch
import torch.nn as nn


class CNNLSTM(nn.Module):
    """Improved CNN -> LSTM classifier for EEG time-series with regularization.

    Input: (batch, n_channels, n_times)
    """

    def __init__(self, n_channels, n_classes, conv_channels=(64, 128), lstm_hidden=128, lstm_layers=1, bidirectional=True, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_channels, conv_channels[0], kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(conv_channels[0], conv_channels[1], kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(2)
        )

        self.lstm_input_size = conv_channels[1]
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        fc_in = lstm_hidden * (2 if bidirectional else 1)
        self.fc1 = nn.Linear(fc_in, 256)
        self.fc1_bn = nn.BatchNorm1d(256)
        self.fc1_drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, n_classes)

    def forward(self, x):
        # x: (batch, n_channels, n_times)
        x = self.conv1(x)
        x = self.conv2(x)
        # now x is (batch, feat, time)
        x = x.permute(0, 2, 1)  # (batch, time, feat)
        out, (h_n, c_n) = self.lstm(x)
        # use last time-step's output
        last = out[:, -1, :]
        last = self.dropout(last)
        x = self.fc1(last)
        x = self.fc1_bn(x)
        x = torch.relu(x)
        x = self.fc1_drop(x)
        logits = self.fc2(x)
        return logits


class SimpleFFN(nn.Module):
    """Simple feedforward network for bandpower features."""
    
    def __init__(self, input_size, n_classes, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(dropout)
        
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(dropout)
        
        self.fc3 = nn.Linear(128, n_classes)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.drop1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.drop2(x)
        
        x = self.fc3(x)
        return x
