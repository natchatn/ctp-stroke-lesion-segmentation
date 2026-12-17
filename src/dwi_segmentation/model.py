"""Single-channel U-Net and dynamic-resolution Swin-Unet for DWI segmentation.

Swin-Unet follows Cao et al. (https://arxiv.org/abs/2105.05537), with Swin-T
encoder parameter names compatible with Microsoft's ImageNet checkpoint.
Dynamic window padding and output cropping preserve the source pixel grid.
"""

import argparse
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint


class DoubleConv(nn.Module):
    """Two 3x3 convolutions that preserve height and width."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet2D(nn.Module):
    """Four downsampling levels with one input channel and one output channel."""

    def __init__(self, base_channels=16):
        super().__init__()
        b = base_channels
        self.enc1 = DoubleConv(1, b)
        self.enc2 = DoubleConv(b, b * 2)
        self.enc3 = DoubleConv(b * 2, b * 4)
        self.enc4 = DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(b * 8, b * 16)

        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(b * 16, b * 8)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(b * 2, b)
        self.head = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x):
        assert x.ndim == 4 and x.shape[1] == 1
        assert x.shape[2] % 16 == 0 and x.shape[3] % 16 == 0

        # Encoder: reduce spatial size while increasing feature channels.
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        center = self.bottleneck(self.pool(e4))

        # Decoder: concatenate features with matching encoder features.
        d4 = self.dec4(torch.cat((self.up4(center), e4), dim=1))
        d3 = self.dec3(torch.cat((self.up3(d4), e3), dim=1))
        d2 = self.dec2(torch.cat((self.up2(d3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))

        # Return raw logits; the loss or inference code handles sigmoid.
        return self.head(d1)


def _windows(x, size):
    """Partition a channels-last grid into non-overlapping windows."""
    b, h, w, c = x.shape
    return x.reshape(b, h//size, size, w//size, size, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, size*size, c)


def _grid(windows, size, batch, height, width):
    return windows.reshape(batch, height//size, width//size, size, size, -1).permute(0, 1, 3, 2, 4, 5).reshape(batch, height, width, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, window):
        super().__init__()
        self.heads, self.window = heads, window
        self.qkv = nn.Linear(dim, 3*dim)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2*window-1)**2, heads))
        coordinates = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        relative = coordinates[:, :, None] - coordinates[:, None, :]
        indices = (relative[0]+window-1)*(2*window-1) + relative[1]+window-1
        self.register_buffer("relative_position_index", indices, persistent=False)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, tokens, mask):
        batch_windows, length, channels = tokens.shape
        q, k, v = self.qkv(tokens).reshape(batch_windows, length, 3, self.heads, channels//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.relative_position_bias_table[self.relative_position_index.flatten()].reshape(length, length, self.heads).permute(2, 0, 1)
        attention_mask = bias.unsqueeze(0)
        if mask is not None:
            attention_mask = attention_mask + mask.repeat(batch_windows//mask.shape[0], 1, 1).unsqueeze(1)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0)
        return self.proj(result.transpose(1, 2).reshape(batch_windows, length, channels))


class SwinMlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, 4*dim), nn.Linear(4*dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, window=7, shifted=False, drop_path=0.0):
        super().__init__()
        self.window, self.shifted, self.drop_path = window, shifted, drop_path
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.mlp = WindowAttention(dim, heads, window), SwinMlp(dim)
        # Cache only one shape: retaining all native patient masks wastes memory.
        self._mask_key, self._mask = None, None

    def _attention_mask(self, h, w, hp, wp, shift, device, dtype):
        key = (h, w, hp, wp, shift, device, dtype)
        if self._mask_key == key:
            return self._mask
        regions = torch.zeros((1, hp, wp, 1), device=device, dtype=dtype)
        if shift:
            spans = (slice(0, -self.window), slice(-self.window, -shift), slice(-shift, None))
            for row, hs in enumerate(spans):
                for column, ws in enumerate(spans):
                    regions[:, hs, ws] = 3*row + column
        labels = _windows(regions, self.window).squeeze(-1)
        blocked = labels.unsqueeze(1) != labels.unsqueeze(2)
        valid = torch.zeros_like(regions)
        valid[:, :h, :w] = 1
        if shift:
            valid = torch.roll(valid, shifts=(-shift, -shift), dims=(1, 2))
        valid_keys = _windows(valid, self.window).squeeze(-1).bool()
        blocked = blocked | ~valid_keys.unsqueeze(1)
        # Finite masking also keeps discarded padded-query rows free of NaNs.
        mask = torch.zeros_like(blocked, dtype=dtype).masked_fill(blocked, -100.0)
        self._mask_key, self._mask = key, mask
        return mask

    def _residual(self, x):
        if self.training and self.drop_path:
            keep = 1-self.drop_path
            sample = torch.empty((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype).bernoulli_(keep)
            return x*sample/keep
        return x

    def forward(self, x):
        b, h, w, _ = x.shape
        size = self.window
        hp, wp = ((h+size-1)//size)*size, ((w+size-1)//size)*size
        shift = size//2 if self.shifted and min(h, w) > size else 0
        tokens = F.pad(self.norm1(x), (0, 0, 0, wp-w, 0, hp-h))
        if shift:
            tokens = torch.roll(tokens, shifts=(-shift, -shift), dims=(1, 2))
        mask = self._attention_mask(h, w, hp, wp, shift, x.device, x.dtype)
        attended = _grid(self.attn(_windows(tokens, size), mask), size, b, hp, wp)
        if shift:
            attended = torch.roll(attended, shifts=(shift, shift), dims=(1, 2))
        x = x + self._residual(attended[:, :h, :w])
        return x + self._residual(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj, self.norm = nn.Conv2d(1, dim, kernel_size=4, stride=4), nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm, self.reduction = nn.LayerNorm(4*dim), nn.Linear(4*dim, 2*dim, bias=False)

    def forward(self, x):
        if x.shape[1] % 2 or x.shape[2] % 2:
            raise ValueError("Patch merging requires the model's internal multiple-of-32 padding.")
        neighbors = torch.cat((x[:, ::2, ::2], x[:, 1::2, ::2], x[:, ::2, 1::2], x[:, 1::2, 1::2]), dim=-1)
        return self.reduction(self.norm(neighbors))


class PatchExpand(nn.Module):
    def __init__(self, dim, factor=2):
        super().__init__()
        self.factor = factor
        self.out_dim = dim//2 if factor == 2 else dim
        self.expand = nn.Linear(dim, factor*factor*self.out_dim, bias=False)
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(self, x):
        b, h, w, _ = x.shape
        f = self.factor
        x = self.expand(x).reshape(b, h, w, f, f, self.out_dim)
        return self.norm(x.permute(0, 1, 3, 2, 4, 5).reshape(b, h*f, w*f, self.out_dim))


class SwinStage(nn.Module):
    def __init__(self, dim, heads, depth, window, rates, use_checkpoint, down=False, up=False):
        super().__init__()
        self.blocks = nn.ModuleList([SwinBlock(dim, heads, window, i % 2 == 1, rates[i]) for i in range(depth)])
        self.use_checkpoint = use_checkpoint
        self.downsample = PatchMerging(dim) if down else None
        self.upsample = PatchExpand(dim) if up else None

    def forward(self, x):
        for block in self.blocks:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                x = activation_checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if self.downsample is not None:
            x = self.downsample(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class SwinUnet2D(nn.Module):
    """Swin-T U-shaped transformer with learned patch expansion and skip fusion.

    Adaptations to the fixed-resolution reference: single-channel patch embed,
    per-window validity/shift masks, internal bottom/right padding to 32 and
    exact cropping back to the incoming grid. No image or target is resized.
    """
    def __init__(self, embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24),
                 window_size=7, drop_path_rate=0.1, use_checkpoint=True):
        super().__init__()
        if len(depths) != 4 or len(num_heads) != 4 or any(d <= 0 for d in depths):
            raise ValueError("Swin-Unet requires four non-empty encoder stages.")
        self.patch_embed = PatchEmbed(embed_dim)
        self.layers, self.layers_up, self.concat_back_dim = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        stage_rates, offset = [], 0
        for i, depth in enumerate(depths):
            dim = embed_dim*2**i
            if dim % num_heads[i]:
                raise ValueError("Stage channels must be divisible by attention heads.")
            stage_rates.append(rates[offset:offset+depth])
            offset += depth
            self.layers.append(SwinStage(dim, num_heads[i], depth, window_size, stage_rates[i], use_checkpoint, down=i < 3))
        self.layers_up.append(PatchExpand(8*embed_dim))
        self.concat_back_dim.append(nn.Identity())
        for stage in (2, 1, 0):
            dim = embed_dim*2**stage
            self.concat_back_dim.append(nn.Linear(2*dim, dim))
            self.layers_up.append(SwinStage(dim, num_heads[stage], depths[stage], window_size, stage_rates[stage], use_checkpoint, up=stage > 0))
        self.norm, self.norm_up = nn.LayerNorm(8*embed_dim), nn.LayerNorm(embed_dim)
        self.up = PatchExpand(embed_dim, factor=4)
        self.output = nn.Conv2d(embed_dim, 1, kernel_size=1, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("Expected DWI tensor (B, 1, H, W).")
        h, w = image.shape[-2:]
        x = self.patch_embed(F.pad(image, (0, (-w) % 32, 0, (-h) % 32)))
        skips = []
        for stage in self.layers:
            skips.append(x)
            x = stage(x)
        x = self.norm(x)
        for i, stage in enumerate(self.layers_up):
            if i:
                x = self.concat_back_dim[i](torch.cat((x, skips[3-i]), dim=-1))
            x = stage(x)
        # The XPU LayerNorm -> channels-last Conv2d path can give incorrect
        # upstream gradients even when forward logits agree with CPU. Materialize
        # NCHW storage here; the CPU/XPU backward regression covers this boundary.
        features = self.up(self.norm_up(x)).permute(0, 3, 1, 2).contiguous()
        logits = self.output(features)
        return logits[:, :, :h, :w]

    def load_pretrained(self, path):
        """Require every encoder parameter, then mirror compatible decoder blocks.

        RGB patch kernels are SUMMED, exactly matching repeated grayscale input.
        Patch expansion, skip-fusion projections and the binary head start fresh.
        Fixed-grid attention masks and classification heads are intentionally omitted.
        """
        path = Path(path).resolve()
        source = torch.load(path, map_location="cpu", weights_only=True)
        source = source.get("model", source)
        if not isinstance(source, dict):
            raise ValueError("Expected an official Swin-T state dictionary.")
        own = dict(self.named_parameters())
        loaded, mirrored, missing = {}, [], []
        for name, parameter in own.items():
            if name.startswith(("patch_embed.", "layers.", "norm.")):
                value = source.get(name)
                if name == "patch_embed.proj.weight" and value is not None and value.shape[1] == 3:
                    value = value.sum(dim=1, keepdim=True)
                if value is None or value.shape != parameter.shape or not torch.isfinite(value).all():
                    missing.append(name)
                else:
                    loaded[name] = value
        if missing:
            raise ValueError(f"Incomplete/incompatible Swin-T encoder weights: {missing[:8]}")
        for name, parameter in own.items():
            if name.startswith("layers_up.") and ".blocks." in name:
                parts = name.split(".")
                source_name = ".".join(["layers", str(3-int(parts[1])), *parts[2:]])
                value = source.get(source_name)
                if value is None or value.shape != parameter.shape or not torch.isfinite(value).all():
                    raise ValueError(f"Incompatible decoder initialization: {name}")
                loaded[name] = value
                mirrored.append(name)
        self.load_state_dict(loaded, strict=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        official = digest == "9f71c168d837d1b99dd1dc29e14990a7a9e8bdc5f673d46b04fe36fe15590ad3"
        return {"filename": path.name, "sha256": digest,
                "source": ("Microsoft Swin-T patch4 window7 ImageNet-1K" if official
                           else "user-supplied compatible Swin encoder checkpoint"),
                "encoder_parameter_tensors": len(loaded)-len(mirrored),
                "decoder_parameter_tensors": len(mirrored), "rgb_to_dwi": "sum_patch_embedding_channels",
                "fresh_components": ["patch_expansion", "skip_fusion", "binary_head", "norm_up"]}


SWIN_CONFIG = {"embed_dim": 96, "depths": [2, 2, 6, 2], "num_heads": [3, 6, 12, 24],
               "window_size": 7, "drop_path_rate": 0.1, "use_checkpoint": True}


def build_model(settings):
    """Restore the architecture recorded by a training checkpoint, without download."""
    if settings["architecture"] == "UNet2D":
        return UNet2D(base_channels=settings.get("base_channels", 16))
    if settings["architecture"] == "SwinUnet2D":
        return SwinUnet2D(**settings["model_config"])
    if settings["architecture"] == "MedSAM2SliceModel":
        if settings.get("cuda_training") is not None:
            from dwi_segmentation.train_cuda import CudaMedSAM2SliceModel
            return CudaMedSAM2SliceModel(spatial_preprocessing=settings.get("spatial_preprocessing"),
                                         cuda_training=settings["cuda_training"])
        from dwi_segmentation.medsam2 import MedSAM2SliceModel
        return MedSAM2SliceModel(spatial_preprocessing=settings.get("spatial_preprocessing"))
    raise ValueError(f"Unsupported architecture: {settings['architecture']}")


def _smoke_test():
    """Check the model with a small synthetic input on CPU."""
    torch.manual_seed(42)
    model = UNet2D(base_channels=16)
    model.eval()
    sample = torch.zeros(1, 1, 32, 32)
    with torch.no_grad():
        output = model(sample)
    assert output.shape == sample.shape
    assert torch.isfinite(output).all()
    print("Model: UNet2D")
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("Device:", next(model.parameters()).device)
    print("Input shape:", tuple(sample.shape))
    print("Output logits shape:", tuple(output.shape))
    print("Smoke check: passed (synthetic data; no training)")


def _swin_check(device, shape, pretrained, use_checkpoint=True):
    """One synthetic update, including tiny targets and padding exclusion."""
    from dwi_segmentation.loss import bce_dice_loss
    from dwi_segmentation.utils import select_device, synchronize_device
    torch.manual_seed(42)
    torch.set_num_threads(2)
    selected = select_device(device)
    model = SwinUnet2D(use_checkpoint=use_checkpoint)
    if pretrained is not None:
        print("Pretrained initialization:", model.load_pretrained(pretrained), flush=True)
    model = model.to(selected).train()
    image = torch.rand(1, 1, *shape, device=selected)
    target = torch.zeros_like(image)
    target[:, :, shape[0]//2, shape[1]//2:shape[1]//2+2] = 1
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    initial = model.output.weight.detach().clone()
    print("Synthetic input:", tuple(image.shape), "| device:", selected, flush=True)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    output = model(image)
    assert output.shape == image.shape
    loss, _, _ = bce_dice_loss(output, target, torch.ones_like(image, dtype=torch.bool), empty_target_dice="skip")
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    synchronize_device(selected)
    assert not torch.equal(initial, model.output.weight)
    print("Output logits:", tuple(output.shape), "| loss:", float(loss.detach()))
    print("Synthetic forward/backward/update: passed; no medical images were loaded.")
    if selected.type == "xpu":
        print("Peak allocated XPU memory (GiB):", round(torch.xpu.max_memory_allocated()/2**30, 3))


if __name__ == "__main__":
    import sys
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("unet", "swin"), default="unet")
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--shape", nargs=2, type=int, default=(64, 64))
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--activation-checkpoint", choices=("on", "off"), default="on")
    args = parser.parse_args()
    if args.architecture == "unet":
        _smoke_test()
    else:
        _swin_check(args.device, args.shape, args.pretrained, args.activation_checkpoint == "on")
