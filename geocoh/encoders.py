"""
Feature extractors for set-level distances (Frechet distance and KID in each feature space).
  inception : pytorch-fid 0.3.0 InceptionV3 pool3 (2048-d), bilinear resize to 299 inside the net.
  ssl4eo    : SSL4EO-S12 ResNet-50, Sentinel-2 RGB, MoCo (Wang et al. 2023; torchgeo weights
              resnet50_sentinel2_rgb_moco-2b57ba8b.pth, CC-BY-4.0). Published input = reflectance x1e4 / 1e4.
              Our TCI is 8-bit; approximate reflectance = TCI * 2000/255 / 10000 (ESA TCI maps reflectance
              0-0.2 to 0-255; saturated pixels are clipped - documented approximation). Bilinear resize to 224
              (no centre crop, to keep the whole tile). Global-average-pooled 2048-d features.
  dinov2    : DINOv2 ViT-S/14 (torch.hub facebookresearch/dinov2), ImageNet normalisation, bilinear resize to
              224, CLS token (384-d).
"""
import numpy as np
import torch
import torch.nn.functional as F

_M = {}
SSL4EO_URL = ('https://hf.co/torchgeo/resnet50_sentinel2_rgb_moco/resolve/efd9723b59a88e9dc1420dc1e96afb25b0630a3c/'
              'resnet50_sentinel2_rgb_moco-2b57ba8b.pth')


def _dev():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _load(name):
    if name in _M:
        return _M[name]
    dev = _dev()
    if name == 'inception':
        from pytorch_fid.inception import InceptionV3
        m = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(dev)
    elif name == 'ssl4eo':
        import timm
        m = timm.create_model('resnet50', in_chans=3, num_classes=0)
        sd = torch.hub.load_state_dict_from_url(SSL4EO_URL, map_location='cpu', progress=False)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not [k for k in missing if not k.startswith('fc')], f'missing keys {missing[:5]}'
        m = m.eval().to(dev)
    elif name == 'dinov2':
        m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').eval().to(dev)
    else:
        raise ValueError(name)
    _M[name] = m
    return m


@torch.no_grad()
def features(images, name, bs=128):
    """images: (N,h,w,3) uint8 TCI."""
    m = _load(name); dev = _dev(); out = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    for i in range(0, len(images), bs):
        x = torch.from_numpy(np.ascontiguousarray(images[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255.
        if name == 'inception':
            f = m(x)[0].flatten(1)
        elif name == 'ssl4eo':
            x = F.interpolate(x * (2000. / 10000.), size=(224, 224), mode='bilinear', align_corners=False)
            f = m(x)
        else:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
            f = m((x - mean) / std)
        out.append(f.float().cpu().numpy().astype(np.float64))
    return np.concatenate(out)
