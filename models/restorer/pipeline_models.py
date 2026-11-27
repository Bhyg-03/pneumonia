import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from pytorch_grad_cam import GradCAMPlusPlus, HiResCAM, LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from restormer_arch import Restormer

class RestormerXRayEnhancer(nn.Module):
    def __init__(self, weights_path: str, device: torch.device, blend_alpha: float = 0.40):
        super().__init__()
        self.device = device
        self.blend_alpha = blend_alpha
        self.net = Restormer(
            inp_channels=1, out_channels=1, dim=48,
            num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
            heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
            bias=False, LayerNorm_type="BiasFree"
        )
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        self.net.load_state_dict(state_dict, strict=True)
        self.net.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def enhance_pil(self, pil_img: Image.Image, work_size: int = 256) -> Image.Image:
        gray_np = np.array(pil_img.convert("L"), dtype=np.float32) / 255.0
        resized = cv2.resize(gray_np, (work_size, work_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).to(self.device)
        restored = torch.clamp(self.net(x), 0.0, 1.0).squeeze().cpu().numpy()
        blended = (1.0 - self.blend_alpha) * resized + (self.blend_alpha * restored)
        blended_uint8 = np.uint8(np.clip(blended * 255.0, 0, 255))
        return Image.fromarray(cv2.cvtColor(blended_uint8, cv2.COLOR_GRAY2RGB))

class MiniDAViT(nn.Module):
    def __init__(self, model_name="efficientformerv2_s2.snap_dist_in1k", num_classes=2, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        self.cnn_head = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim + 64, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        global_feat = self.backbone(x)
        gray = x.mean(dim=1, keepdim=True)
        local_feat = self.cnn_head(gray).flatten(1)
        combined = torch.cat([global_feat, local_feat], dim=1)
        return self.classifier(combined)
