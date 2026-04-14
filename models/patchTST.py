import torch
import torch.nn as nn
from transformers import PatchTSTConfig, PatchTSTForPrediction

class StockPatchTST(nn.Module):
    def __init__(self, num_features=12, context_length=10, d_model=16, 
                 n_heads=4, num_layers=3, dropout=0.3, patch_length=5, 
                 stride=2, noise_std=0.0):
        super(StockPatchTST, self).__init__()
        
        self.config = PatchTSTConfig(
            num_input_channels=num_features,
            context_length=context_length,
            prediction_length=1, # We still forecast 1 step ahead
            patch_length=patch_length,
            stride=stride,
            d_model=d_model,
            num_attention_heads=n_heads,
            num_hidden_layers=num_layers,
            dropout=dropout,
            use_cls_token=False,
            scaling="std" 
        )
        
        # 1. The Core Transformer (Hugging Face)
        self.model = PatchTSTForPrediction(self.config)
        
        # 2. Custom Regression Head
        # This layer takes all 12 forecasted features and merges them into 1 prediction
        # (The Log Return)
        self.regression_head = nn.Linear(num_features, 1)

    def forward(self, x):
        """
        Input x: [Batch, 10, 12]
        """
        # Forward pass through HF model
        outputs = self.model(past_values=x)
        
        # predictions shape: [Batch, 1, 12] 
        # (It predicted the next step for all your 12 indicators)
        predictions = outputs.prediction_outputs 
        
        # Remove the time dimension: [Batch, 12]
        predictions = predictions.squeeze(1)
        
        # 3. Map the 12 indicators to your 1 Log Return target
        log_return_pred = self.regression_head(predictions)
        
        return log_return_pred.squeeze() # Returns [Batch]