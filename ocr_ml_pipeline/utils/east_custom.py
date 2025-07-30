import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class EAST(nn.Module):
    def __init__(self, pretrained=True):
        super(EAST, self).__init__()
        self.backbone = resnet18(pretrained=pretrained)

        # Extract intermediate ResNet blocks
        self.layer1 = nn.Sequential(
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.relu,
            self.backbone.maxpool,
            self.backbone.layer1  # Output: [B, 64, 64, 64]
        )
        self.layer2 = self.backbone.layer2  # [B, 128, 32, 32]
        self.layer3 = self.backbone.layer3  # [B, 256, 16, 16]
        self.layer4 = self.backbone.layer4  # [B, 512, 8, 8]

        # Reduce dimensions to 128 for FPN
        self.reduce1 = nn.Conv2d(64, 128, 1)
        self.reduce2 = nn.Conv2d(128, 128, 1)
        self.reduce3 = nn.Conv2d(256, 128, 1)
        self.reduce4 = nn.Conv2d(512, 128, 1)

        # Merge blocks with GroupNorm
        self.merge3 = self._merge_block()
        self.merge2 = self._merge_block()
        self.merge1 = self._merge_block()

        # Dropout before head
        self.dropout = nn.Dropout2d(0.3)

        # Score head
        self.score_head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(4, 64), nn.ReLU(inplace=True),
            self.dropout,
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )

        # Geometry head
        self.geo_head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(4, 64), nn.ReLU(inplace=True),
            self.dropout,
            nn.Conv2d(64, 5, 1)
        )

    def _merge_block(self):
        return nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(4, 128),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Feature maps
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        # Channel align
        f1 = self.reduce1(f1)
        f2 = self.reduce2(f2)
        f3 = self.reduce3(f3)
        f4 = self.reduce4(f4)

        # Top-down fusion
        y = f4
        y = F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False) + f3
        y = self.merge3(y)
        y = F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False) + f2
        y = self.merge2(y)
        y = F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False) + f1
        y = self.merge1(y)

        # Heads
        score = self.score_head(y)
        geo = self.geo_head(y)

        return score, geo
