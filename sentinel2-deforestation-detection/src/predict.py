import numpy as np
import torch

from src.unet import UNet


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path, device=None):
    device = device or get_device()
    model = UNet()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict_proba(model, image, device=None, tile=256, stride=128, batch=16):
    """image: uint8 array (4, H, W), the same kind of tiles the model trained on.
    Returns float32 (H, W): probability that each pixel is forest.
    Overlapping tiles are averaged, which avoids visible seams."""
    device = device or get_device()
    _, h, w = image.shape

    def padded(n):
        return tile if n <= tile else tile + int(np.ceil((n - tile) / stride)) * stride

    ph, pw = padded(h) - h, padded(w) - w
    img = np.pad(image, ((0, 0), (0, ph), (0, pw)), mode="reflect")
    H, W = img.shape[1:]

    coords = [(y, x) for y in range(0, H - tile + 1, stride)
                     for x in range(0, W - tile + 1, stride)]
    acc = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)

    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        x = np.stack([img[:, y:y + tile, x0:x0 + tile] for y, x0 in chunk])
        x = torch.from_numpy(x).float().div(255.0).to(device)
        p = torch.sigmoid(model(x))[:, 0].cpu().numpy()
        for (y, x0), pi in zip(chunk, p):
            acc[y:y + tile, x0:x0 + tile] += pi
            cnt[y:y + tile, x0:x0 + tile] += 1

    return (acc / np.maximum(cnt, 1))[:h, :w]