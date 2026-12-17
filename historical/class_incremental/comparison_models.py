"""Incremental architecture controls sharing the original trained base expert.

Only newly introduced experts change architecture. A single bottleneck is used
for both branch outputs, so their two routing weights sum to a task weight.
This keeps the router shape identical and counts shared parameters only once.
"""
import torch
from torch import nn
from torch.nn import functional as F
from run_dca_incremental import UniversalDSTANet
from universal_model import Continual_ADEF_Engine, FeatureRecalibration_SE, DynamicSoftThresholding


class Bottleneck(nn.Module):
    def __init__(self, dim, matched=False):
        super().__init__()
        width = dim // 2 if matched else dim // 4
        self.net = nn.Sequential(nn.Linear(dim, width), nn.ReLU(), nn.Linear(width, dim))
        if matched:
            self.scale = nn.Parameter(torch.zeros(dim))
            self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        delta = self.net(x)
        if hasattr(self, 'scale'):
            delta = delta + self.scale * x + self.bias
        return delta


class ResidualExpert(nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def forward(self, x):
        return x + self.delta(x)


class ComparisonEngine(Continual_ADEF_Engine):
    def __init__(self, channel, variant='dual', routing='softmax', temperature=1.0):
        super().__init__(channel)
        self.variant, self.routing, self.temperature = variant, routing, temperature
        if temperature <= 0:
            raise ValueError('temperature must be positive')

    def add_new_task_experts(self, device):
        for module in (self.se_experts, self.dst_experts):
            for p in module.parameters():
                p.requires_grad_(False)
        if self.variant == 'dual':
            se, dst = FeatureRecalibration_SE(self.channel), DynamicSoftThresholding(self.channel)
        else:
            delta = Bottleneck(self.channel, matched=self.variant == 'matched_bottleneck')
            se, dst = ResidualExpert(delta), delta
        self.se_experts.append(se.to(device))
        self.dst_experts.append(dst.to(device))
        self.num_tasks += 1
        old = self.router[2]
        replacement = nn.Linear(self.channel // 4, self.num_tasks * 2).to(device)
        with torch.no_grad():
            replacement.weight[:old.out_features].copy_(old.weight)
            replacement.bias[:old.out_features].copy_(old.bias)
        self.router[2] = replacement

    def forward(self, x):
        # Stage zero preserves the original base-task representation exactly.
        if self.num_tasks == 1:
            return super().forward(x)
        if self.routing == 'uniform':
            weights = x.new_full((len(x), 2 * self.num_tasks), 1 / (2 * self.num_tasks))
        else:
            weights = F.softmax(self.router(x) / self.temperature, dim=1)
        out = torch.zeros_like(x)
        for i in range(self.num_tasks):
            out = out + weights[:, 2*i:2*i+1] * self.se_experts[i](x)
            out = out + weights[:, 2*i+1:2*i+2] * (x + self.dst_experts[i](x))
        return out


def build_model(stat_dim, cfg, task_count=1, device='cpu'):
    model = UniversalDSTANet(stat_dim=stat_dim, embed_dim=cfg['embed_dim'], enc_type='local_global')
    if 'comparison_variant' in cfg:
        model.fusion_block = ComparisonEngine(cfg['embed_dim'], cfg['comparison_variant'],
                                             cfg['comparison_routing'], cfg['comparison_temperature'])
    model.to(device)
    for _ in range(task_count - 1):
        model.fusion_block.add_new_task_experts(torch.device(device))
    return model
