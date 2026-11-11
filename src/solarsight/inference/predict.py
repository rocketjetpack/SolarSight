"""Model inference utilities."""

import torch


@torch.inference_mode()
def predict(model, image, device):
    model.eval()
    image = image.to(device)
    logits = model(image)
    return torch.sigmoid(logits)
