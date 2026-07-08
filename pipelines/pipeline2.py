import torch
import torch.nn as nn
import torch.nn.functional as F

class DinoV2MemoryEnhancer(nn.Module):
    def __init__(self, dinov2_model_name='vit_small_patch14_dinov2.lvd142m', key_dim=64):
        """
        DINOv2 Memory Enhancer for Pipeline 2 (Parameter-free / Training-free).
        Fuses DINOv2 visual features with the tracker's (Cutie's) visual keys.
        
        Args:
            dinov2_model_name (str): Ignored, kept for API compatibility.
            key_dim (int): Key dimension of Cutie tracker (usually 64).
        """
        super(DinoV2MemoryEnhancer, self).__init__()
        self.key_dim = key_dim
        
        # Load DINOv2 model via torch.hub (independent of local timm version)
        print("Loading DINOv2 model via torch.hub: facebookresearch/dinov2 -> dinov2_vits14")
        self.dinov2 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        for param in self.dinov2.parameters():
            param.requires_grad = False
            
    def forward(self, original_key, image):
        """
        Fuses DINOv2 features with the visual key in a completely training-free manner.
        """
        B, C, H_key, W_key = original_key.shape
        
        # Resize image for DINOv2 to a standard resolution (448x448) for efficiency
        dino_in = F.interpolate(image, size=(448, 448), mode='bilinear', align_corners=False)
        
        # Normalize image to standard ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=image.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=image.device).view(1, 3, 1, 1)
        dino_in = (dino_in - mean) / std
        
        with torch.no_grad():
            features = self.dinov2.forward_features(dino_in)
            if isinstance(features, dict):
                patch_features = features["x_norm_patchtokens"]
            else:
                patch_features = features[:, 1:, :] # fallback
            
        B_d, N_d, C_d = patch_features.shape
        grid_size = int(N_d ** 0.5)
        
        # Reshape sequence of tokens to 2D spatial feature map [B, 384, grid_size, grid_size]
        dino_feats = patch_features.transpose(1, 2).reshape(B, C_d, grid_size, grid_size)
        
        # Slice DINOv2 channels to match key dimension (64) - Parameter-free!
        dino_key = dino_feats[:, :self.key_dim, :, :]
        
        # Spatial interpolation to match original key shape [H_key, W_key]
        dino_key = F.interpolate(dino_key, size=(H_key, W_key), mode='bilinear', align_corners=False)
        
        # Fuse keys using a fixed blending coefficient (alpha=0.3) - Parameter-free!
        alpha = 0.3
        fused_key = (1.0 - alpha) * original_key + alpha * dino_key
        
        return fused_key
