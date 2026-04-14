import torch
import torch.nn as nn

class StockLSTM(nn.Module):
    def __init__(self, num_features=12, hidden_dim=64, num_layers=2, dropout=0.2):
        super(StockLSTM, self).__init__()
        
        # The LSTM Layer
        # batch_first=True means we provide input as [Batch, Seq, Feature]
        self.lstm = nn.ModuleList()
        self.lstm = nn.LSTM(
            input_size=num_features, 
            hidden_size=hidden_dim, 
            num_layers=num_layers, 
            batch_first=True, 
            dropout=dropout
        )
        
        # The Output Head
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: [Batch, Seq_Len, Features]
        
        # 1. Pass through LSTM
        # out shape: [Batch, Seq_Len, Hidden_Dim]
        # _ contains the hidden and cell states (we don't need them here)
        lstm_out, _ = self.lstm(x)
        
        # 2. We only care about the output of the VERY LAST day in the sequence
        # last_time_step shape: [Batch, Hidden_Dim]
        last_time_step = lstm_out[:, -1, :]
        
        # 3. Final prediction
        last_time_step = self.dropout(last_time_step)
        prediction = self.fc(last_time_step)
        
        return prediction.squeeze()