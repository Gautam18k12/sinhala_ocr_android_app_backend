import os
import torch
from ocr_ml_pipeline.utils.east_custom import EAST  # This is your class

# Path to your trained model checkpoint
MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'east_model.pth')
)

def load_east_model(device='cpu'):
    model = EAST(pretrained=False)  # Don't load ResNet pretrained weights again
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model.to(device)
