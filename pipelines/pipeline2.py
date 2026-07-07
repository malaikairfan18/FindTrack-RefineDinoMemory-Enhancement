import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class DinoV2MemoryEnhancer(nn.Module):
    def __init__(self, dinov2_model_name='vit_small_patch14_dinov2.lvd142m', key_dim=64):
        """
        DINOv2 Memory Enhancer for Pipeline 2.
        Fuses DINOv2 visual features with the tracker's (Cutie's) visual keys.
        
        Args:
            dinov2_model_name (str): Timm model name for DINOv2.
            key_dim (int): Key dimension of Cutie tracker (usually 64).
        """
        super(DinoV2MemoryEnhancer, self).__init__()
        print(f"Initializing DINOv2 Memory Enhancer: {dinov2_model_name}")
        
        # 1. Load DINOv2 model via torch.hub (independent of local timm version)
        print("Loading DINOv2 model via torch.hub: facebookresearch/dinov2 -> dinov2_vits14")
        self.dinov2 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        # Freeze DINOv2 weights to avoid backpropagation overhead
        for param in self.dinov2.parameters():
            param.requires_grad = False
            
        dinov2_embed_dim = getattr(self.dinov2, 'embed_dim', 384) # 384 for vit_small
        
        # 2. Orthogonal projection layer to align DINOv2 feature dimensions to key_dim
        # Orthogonal initialization preserves distances and semantic structures in visual affinity calculations
        self.proj = nn.Conv2d(in_channels=dinov2_embed_dim, out_channels=key_dim, kernel_size=1)
        nn.init.orthogonal_(self.proj.weight)
        
        # 3. Learnable fusion weights
        self.w_key = nn.Parameter(torch.ones(1) * 0.5)
        self.w_dino = nn.Parameter(torch.ones(1) * 0.5)
        
    def forward(self, original_key, image):
        """
        Fuses DINOv2 features with the visual key.
        
        Args:
            original_key (torch.Tensor): Original key tensor, shape [B, 64, H_key, W_key]
            image (torch.Tensor): Input image tensor, shape [B, 3, H, W]
        Returns:
            torch.Tensor: Enhanced key tensor of shape [B, 64, H_key, W_key]
        """
        B, C, H_key, W_key = original_key.shape
        
        # Resize image for DINOv2 to a standard resolution (448x448) for efficiency
        dino_in = F.interpolate(image, size=(448, 448), mode='bilinear', align_corners=False)
        
        # Normalize image to standard ImageNet normalization (which DINOv2 expects)
        # Assuming image is in range [0, 1]
        mean = torch.tensor([0.485, 0.456, 0.406], device=image.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=image.device).view(1, 3, 1, 1)
        dino_in = (dino_in - mean) / std
        
        with torch.no_grad():
            features = self.dinov2.forward_features(dino_in)
            if isinstance(features, dict):
                patch_features = features["x_norm_patchtokens"]
            else:
                patch_features = features[:, 1:, :] # fallback if it returns a tensor
            
        B_d, N_d, C_d = patch_features.shape
        grid_size = int(N_d ** 0.5)
        
        # Reshape sequence of tokens to 2D spatial feature map
        dino_feats = patch_features.transpose(1, 2).reshape(B, C_d, grid_size, grid_size)
        
        # Project and resize to match original key shape
        dino_key = self.proj(dino_feats)
        dino_key = F.interpolate(dino_key, size=(H_key, W_key), mode='bilinear', align_corners=False)
        
        # Fuse keys
        fused_key = self.w_key * original_key + self.w_dino * dino_key
        return fused_key
