import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 📊 1. 稳定的左塔：统计特征编码器 (GLU)
# ==========================================
class DSTA_Encoder_GLU(nn.Module):
    def __init__(self, input_dim, embed_dim=128):
        super(DSTA_Encoder_GLU, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.gate1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, embed_dim)
        self.gate2 = nn.Linear(256, embed_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h1 = self.fc1(x) * F.silu(self.gate1(x))
        h1 = self.dropout(self.bn1(h1))
        return self.fc2(h1) * F.silu(self.gate2(h1))

# ==========================================
# 🧬 2. 右塔备用引擎 (纯 Transformer & 纯 TCN)
# ==========================================
class Sequence_Encoder_Transformer(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, num_layers=2, max_len=1024):
        super(Sequence_Encoder_Transformer, self).__init__()
        self.embedding = nn.Embedding(257, embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, 
            dim_feedforward=embed_dim * 2, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x):
        if x.max() <= 1.0: x = torch.round(x * 255.0)
        x_safe = torch.clamp(x, 0, 256).long()
        seq_len = x_safe.size(1)
        x_emb = self.embedding(x_safe) + self.pos_embedding[:, :seq_len, :]
        out = torch.mean(self.transformer(x_emb), dim=1) 
        return self.proj(out)

class Sequence_Encoder_TCN(nn.Module):
    def __init__(self, embed_dim=128):
        super(Sequence_Encoder_TCN, self).__init__()
        self.embedding = nn.Embedding(257, embed_dim)
        self.cnn = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
    def forward(self, x):
        if x.max() <= 1.0: x = torch.round(x * 255.0)
        x_safe = torch.clamp(x, 0, 256).long()
        x_emb = self.embedding(x_safe).transpose(1, 2)
        return self.cnn(x_emb).squeeze(-1)

# ==========================================
# 🚀 3. 右塔核心引擎：最强底盘 LocalGlobal
# ==========================================
class Sequence_Encoder_LocalGlobal(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, num_layers=2, max_len=1024):
        super(Sequence_Encoder_LocalGlobal, self).__init__()
        self.embedding = nn.Embedding(257, embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, 
            dim_feedforward=embed_dim * 2, dropout=0.1, batch_first=True
        )
        self.global_engine = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.local_engine = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fusion_proj = nn.Linear(embed_dim * 2, embed_dim)

    def forward(self, x):
        if x.max() <= 1.0: x = torch.round(x * 255.0)
        x_safe = torch.clamp(x, 0, 256).long()
        seq_len = x_safe.size(1)
        
        x_emb = self.embedding(x_safe) 
        
        x_global = x_emb + self.pos_embedding[:, :seq_len, :]
        out_global = self.global_engine(x_global)
        out_global = torch.mean(out_global, dim=1) 
        
        x_local = x_emb.transpose(1, 2) 
        out_local = self.local_engine(x_local).squeeze(-1) 
        
        out_combined = torch.cat([out_global, out_local], dim=1)
        return self.fusion_proj(out_combined)

# ==========================================
# 🛡️ 4. 提取双雄：SE放大器 & DST去噪器
# ==========================================
class FeatureRecalibration_SE(nn.Module):
    """通道重标定特征放大"""
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.BatchNorm1d(channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid() 
        )
    def forward(self, x):
        scales = self.fc(torch.abs(x))
        return x * scales

class DynamicSoftThresholding(nn.Module):
    """自适应信号降噪阈值收缩"""
    def __init__(self, channel):
        super(DynamicSoftThresholding, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // 4),
            nn.BatchNorm1d(channel // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channel // 4, channel),
            nn.Sigmoid()
        )
    def forward(self, x):
        abs_x = torch.abs(x)
        abs_mean = torch.mean(abs_x, dim=1, keepdim=True)
        scales = self.fc(abs_x)
        threshold = abs_mean * scales
        return torch.sign(x) * F.relu(abs_x - threshold)

# ==========================================
# 🧠 5. 升级重构：支持持续学习的动态专家池 (Continual ADEF Engine)
# ==========================================
class Continual_ADEF_Engine(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.channel = channel
        self.num_tasks = 1
        
        # 使用 ModuleList 维护可动态扩展的专家池
        self.se_experts = nn.ModuleList([FeatureRecalibration_SE(channel)])
        self.dst_experts = nn.ModuleList([DynamicSoftThresholding(channel)])
        
        # 动态路由器：输出维度随着专家数量动态增加
        self.router = nn.Sequential(
            nn.Linear(channel, channel // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channel // 4, self.num_tasks * 2) 
        )

    def forward(self, x):
        route_logits = self.router(x)
        weights = F.softmax(route_logits, dim=1) 
        
        final_out = torch.zeros_like(x)
        
        # 遍历当前激活的所有专家进行协同融合
        for i in range(self.num_tasks):
            out_se = self.se_experts[i](x)
            out_dst = x + self.dst_experts[i](x)
            
            w_se = weights[:, 2*i : 2*i+1]
            w_dst = weights[:, 2*i+1 : 2*i+2]
            
            final_out += (w_se * out_se) + (w_dst * out_dst)
            # final_out += (w_dst * out_dst)
            # final_out += (w_se * out_se)
            
        return final_out

    def add_new_task_experts(self, device):
        """核心机制：概念漂移发生时，冻结旧专家，生长新专家"""
        # 1. 冻结旧知识
        for param in self.se_experts.parameters(): param.requires_grad = False
        for param in self.dst_experts.parameters(): param.requires_grad = False
        
        # 2. 扩容专家池
        self.se_experts.append(FeatureRecalibration_SE(self.channel).to(device))
        self.dst_experts.append(DynamicSoftThresholding(self.channel).to(device))
        self.num_tasks += 1
        
        # 3. 重置并继承路由器的权重
        old_router_weights = self.router[2].weight.data.clone()
        old_router_bias = self.router[2].bias.data.clone()
        
        self.router[2] = nn.Linear(self.channel // 4, self.num_tasks * 2).to(device)
        self.router[2].weight.data[:(self.num_tasks-1)*2] = old_router_weights
        self.router[2].bias.data[:(self.num_tasks-1)*2] = old_router_bias

# ==========================================
# 👑 6. 主模型：具备多维协同约束的双塔解耦架构
# ==========================================
class UniversalDSTANet(nn.Module):
    def __init__(self, stat_dim, embed_dim=128, tower_mode='dual', enc_type='local_global', dropout=0.1, **kwargs):
        super(UniversalDSTANet, self).__init__()
        self.tower_mode = tower_mode
        self.embed_dim = embed_dim
        
        self.left_tower = DSTA_Encoder_GLU(input_dim=stat_dim, embed_dim=embed_dim)
        
        if enc_type == 'local_global':
            self.right_tower = Sequence_Encoder_LocalGlobal(embed_dim=embed_dim)
        elif enc_type == 'transformer':
            self.right_tower = Sequence_Encoder_Transformer(embed_dim=embed_dim)
        else:
            self.right_tower = Sequence_Encoder_TCN(embed_dim=embed_dim)
            
        # 🔥 将原有的 Fusion Block 替换为新的持续学习引擎
        self.fusion_block = Continual_ADEF_Engine(channel=embed_dim)
            
        if self.tower_mode == 'dual':
            self.modality_attention = nn.Sequential(
                nn.Linear(embed_dim * 2, 64),
                nn.ReLU(),
                nn.Linear(64, 2),
                nn.Sigmoid() 
            )
            proj_in_dim = embed_dim * 2
        else:
            proj_in_dim = embed_dim
            
        self.projection_head = nn.Sequential(
            nn.Linear(proj_in_dim, embed_dim * 2),
            nn.BatchNorm1d(embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim) 
        )

    def forward(self, x_stat, x_seq, return_ib_penalty=False):
        ib_penalty = torch.tensor(0.0).to(x_seq.device)
        
        if self.tower_mode == 'seq_only':
            h_final = self.right_tower(x_seq)
        elif self.tower_mode == 'stat_only':
            h_final = self.left_tower(x_stat)
        else: 
            h_stat = self.left_tower(x_stat)
            h_seq_raw = self.right_tower(x_seq)
            
            h_seq_clean = self.fusion_block(h_seq_raw)
            
            h_concat = torch.cat([h_stat, h_seq_clean], dim=1)
            weights = self.modality_attention(h_concat)
            w_stat, w_seq = weights[:, 0:1], weights[:, 1:2]
            
            h_stat_gated = h_stat * w_stat
            h_seq_gated = h_seq_clean * w_seq
            
            if return_ib_penalty:
                penalty_stat = w_stat * (1.0 - w_stat)
                penalty_seq = w_seq * (1.0 - w_seq)
                polarization_loss = torch.mean(penalty_stat + penalty_seq)
                
                h_stat_norm = F.normalize(h_stat, p=2, dim=1)
                h_seq_norm = F.normalize(h_seq_clean, p=2, dim=1)
                cosine_sim = torch.sum(h_stat_norm * h_seq_norm, dim=1)
                orthogonal_loss = torch.mean(torch.abs(cosine_sim))
                
                ib_penalty = polarization_loss + orthogonal_loss
                
            h_final = torch.cat([h_stat_gated, h_seq_gated], dim=1)
        
        z = F.normalize(self.projection_head(h_final), dim=1)
        
        if return_ib_penalty: 
            return z, ib_penalty
        return z