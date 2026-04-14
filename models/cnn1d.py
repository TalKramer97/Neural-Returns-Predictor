import torch
import torch.nn as nn
import torch.nn.functional as F

class StockCNN1D(nn.Module):
    def __init__(self, num_features=12, context_length=10, dropout=0.2):
        super(StockCNN1D, self).__init__()
        
        # 1. Convolutional Layer
        # in_channels = num_features (the 12 indicators)
        # out_channels = number of filters (patterns) to learn
        # kernel_size = 3 (looks at 3-day windows)
        self.conv1 = nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=3, padding=1)
        
        # 2. Second Conv Layer to find deeper patterns
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        
        # 3. Regularization and Pooling
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.AdaptiveAvgPool1d(1) # Reduces the sequence to a single value per filter
        
        # 4. Final Regression Head
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        # PyTorch Conv1d expects shape: [Batch, Channels, Length]
        # Our data is: [Batch, Length, Channels] -> We need to transpose (swap dimensions)
        x = x.transpose(1, 2)
        
        # Pass through layers with ReLU activation
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        # Global Average Pooling to flatten the spatial info
        x = self.pool(x).squeeze(-1)
        
        x = self.dropout(x)
        prediction = self.fc(x)
        
        return prediction.squeeze()