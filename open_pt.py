import torch

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

path = "models/base_config.pt"
info = torch.load(path, map_location="cpu", weights_only = False)

print(info["vectors"])
