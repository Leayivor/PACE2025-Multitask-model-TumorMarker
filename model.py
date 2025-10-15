import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # depthwise conv
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None

    def forward(self, x):
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
        return shortcut + x

class UNetConvNeXt(nn.Module):
    def __init__(self, num_classes=3, seg_out_channels=1):
        super(UNetConvNeXt, self).__init__()

        self.encoder = timm.create_model('convnext_tiny', pretrained=True, features_only=True)
        encoder_channels = self.encoder.feature_info.channels() 

        # Decoder with ConvNeXt-style blocks
        self.decoder4 = self._decoder_block(encoder_channels[3], encoder_channels[2])
        self.decoder3 = self._decoder_block(encoder_channels[2], encoder_channels[1])
        self.decoder2 = self._decoder_block(encoder_channels[1], encoder_channels[0])
        self.decoder1 = self._decoder_block(encoder_channels[0], 64)

        self.final_segmentation = nn.Conv2d(64, seg_out_channels, kernel_size=1)

        # Classifier using ConvNeXt block before pooling
        self.classifier_block = ConvNeXtBlock(encoder_channels[-1])
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(encoder_channels[-1], num_classes)
        )

    def _decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),  # match dims
            ConvNeXtBlock(out_channels),
            ConvNeXtBlock(out_channels)
        )

    def forward(self, x):
        # Encoder
        feats = self.encoder(x)  # list of feature maps
        e1, e2, e3, e4 = feats

        # Classification head
        cls_feat = self.classifier_block(e4)
        cls_out = self.classifier(cls_feat)

        # Decoder
        d4 = self.decoder4(e4)
        d4 = F.interpolate(d4, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.decoder3(d4 + e3)

        d3 = F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.decoder2(d3 + e2)

        d2 = F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.decoder1(d2 + e1)

        seg_out = self.final_segmentation(d1)

        return seg_out, cls_out
    


