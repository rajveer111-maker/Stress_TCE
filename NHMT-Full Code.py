"""
NeuroHierarch-Mamba-GCN-Transformer (NHMT) Architecture
Hierarchical Neural Network for Multi-Task EEG Classification

Dataset: SAM40 (32 channels × 3200 samples)
Tasks: 4-class cognitive, binary stress, mental workload, cross-subject generalization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.io as sio
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
import math
from typing import Optional, Tuple, List, Dict
from einops import rearrange, repeat
from collections import OrderedDict

class LearnableEEGPreprocessor(nn.Module):
    """Adaptive preprocessing with learnable filters and artifact removal"""
    
    def __init__(self, n_channels=32, seq_len=3200, n_filters=16):
        super().__init__()
        
        # Multi-Scale Temporal Filter Bank
        self.temporal_filters = nn.ModuleDict({
            'low_freq': nn.Conv1d(n_channels, n_channels, kernel_size=51, padding=25, groups=n_channels),
            'mid_freq': nn.Conv1d(n_channels, n_channels, kernel_size=25, padding=12, groups=n_channels),
            'high_freq': nn.Conv1d(n_channels, n_channels, kernel_size=11, padding=5, groups=n_channels),
            'gamma': nn.Conv1d(n_channels, n_channels, kernel_size=5, padding=2, groups=n_channels)
        })
        
        # Spatial attention
        self.spatial_attention = nn.MultiheadAttention(embed_dim=n_channels, num_heads=8, batch_first=True)
        self.spatial_norm = nn.LayerNorm(n_channels)
        
        # Artifact detection
        self.artifact_detector = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=33, padding=16),
            nn.GELU(),
            nn.Conv1d(64, 32, kernel_size=17, padding=8),
            nn.GELU(),
            nn.Conv1d(32, n_channels, kernel_size=9, padding=4),
            nn.Sigmoid()
        )
        
        # Channel weighting
        self.channel_weights = nn.Parameter(torch.ones(n_channels))
        self.fusion_gate = nn.Linear(n_channels * 4, n_channels)
        
    def forward(self, x):
        batch_size, n_channels, seq_len = x.shape
        
        # Multi-frequency filtering
        filtered_signals = []
        for freq_name, filter_layer in self.temporal_filters.items():
            filtered = filter_layer(x)
            filtered_signals.append(filtered)
        
        # Spatial attention across channels
        x_spatial = x.transpose(1, 2)
        attended, _ = self.spatial_attention(x_spatial, x_spatial, x_spatial)
        attended = self.spatial_norm(attended + x_spatial)
        attended = attended.transpose(1, 2)
        
        # Artifact removal
        artifact_mask = self.artifact_detector(x)
        clean_signal = x * artifact_mask
        
        # Adaptive fusion
        all_signals = torch.cat(filtered_signals, dim=1)
        all_signals_pooled = F.adaptive_avg_pool1d(all_signals, 1).squeeze(-1)
        fusion_weights = torch.sigmoid(self.fusion_gate(all_signals_pooled)).unsqueeze(-1)
        
        # Weighted combination with residual
        output = (clean_signal + attended) * fusion_weights * self.channel_weights.view(1, -1, 1)
        
        return output, artifact_mask

class FractalConvBlock(nn.Module):
    """Multi-scale convolutional block with fractal structure"""
    
    def __init__(self, in_channels, out_channels, depth=3):
        super().__init__()
        self.depth = depth
        
        # Multi-scale convolutions
        self.scale_convs = nn.ModuleList()
        for i in range(depth):
            scale_factor = 2 ** i
            self.scale_convs.append(nn.ModuleDict({
                'temporal': nn.Conv1d(in_channels, out_channels//depth, 
                                    kernel_size=min(51//scale_factor, 3), 
                                    padding=min(25//scale_factor, 1)),
                'depthwise': nn.Conv1d(out_channels//depth, out_channels//depth, 
                                     kernel_size=min(21//scale_factor, 3), 
                                     padding=min(10//scale_factor, 1), 
                                     groups=out_channels//depth),
                'pointwise': nn.Conv1d(out_channels//depth, out_channels//depth, kernel_size=1)
            }))
        
        # Inception-style fusion
        self.inception_fusion = nn.ModuleDict({
            'branch1': nn.Conv1d(out_channels, out_channels//4, kernel_size=1),
            'branch2': nn.Sequential(
                nn.Conv1d(out_channels, out_channels//4, kernel_size=1),
                nn.Conv1d(out_channels//4, out_channels//4, kernel_size=3, padding=1)
            ),
            'branch3': nn.Sequential(
                nn.Conv1d(out_channels, out_channels//4, kernel_size=1),
                nn.Conv1d(out_channels//4, out_channels//4, kernel_size=5, padding=2)
            ),
            'branch4': nn.Sequential(
                nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
                nn.Conv1d(out_channels, out_channels//4, kernel_size=1)
            )
        })
        
        # Squeeze-and-excitation attention
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_channels, out_channels//16, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(out_channels//16, out_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.norm = nn.BatchNorm1d(out_channels)
        
    def forward(self, x):
        residual = self.residual_conv(x)
        
        # Multi-scale processing
        scale_outputs = []
        for scale_conv in self.scale_convs:
            out = F.gelu(scale_conv['temporal'](x))
            out = F.gelu(scale_conv['depthwise'](out))
            out = scale_conv['pointwise'](out)
            scale_outputs.append(out)
        
        multi_scale = torch.cat(scale_outputs, dim=1)
        
        # Inception fusion
        inception_outputs = []
        for branch in self.inception_fusion.values():
            inception_outputs.append(branch(multi_scale))
        
        fused = torch.cat(inception_outputs, dim=1)
        
        # Squeeze-and-excitation
        se_weights = self.se_block(fused)
        attended = fused * se_weights
        
        output = self.norm(attended + residual)
        return output

class MambaBlock(nn.Module):
    """State-space model for temporal sequence processing"""
    
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        
        self.x_proj = nn.Linear(self.d_inner, d_state * 2)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model)
        
        A = repeat(torch.arange(1, d_state + 1), 'n -> d n', d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
    def forward(self, x):
        batch, seqlen, dim = x.shape
        
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        
        x = rearrange(x, 'b l d -> b d l')
        x = self.conv1d(x)[:, :, :seqlen]
        x = rearrange(x, 'b d l -> b l d')
        x = F.silu(x)
        
        A = -torch.exp(self.A_log.float())
        
        delta_bc = self.x_proj(x)
        delta, B = delta_bc.chunk(2, dim=-1)
        C = B
        
        delta = F.softplus(self.dt_proj(x))
        
        # Simplified SSM computation
        y = x * self.D.unsqueeze(0).unsqueeze(0)
        
        z = F.silu(z)
        output = y * z
        output = self.out_proj(output)
        
        return output

class DynamicGraphBlock(nn.Module):
    """Dynamic graph neural network for electrode relationships"""
    
    def __init__(self, n_channels=32, hidden_dim=64, n_heads=8):
        super().__init__()
        self.n_channels = n_channels
        self.hidden_dim = hidden_dim
        
        self.node_embedding = nn.Linear(1, hidden_dim)
        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.graph_attention_layers = nn.ModuleList([
            GATConv(hidden_dim, hidden_dim // n_heads, heads=n_heads, concat=True, dropout=0.1)
            for _ in range(3)
        ])
        
        self.graph_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, n_channels)
        
        self.register_buffer('electrode_positions', self._get_electrode_positions())
        
    def _get_electrode_positions(self):
        positions = torch.randn(32, 3)
        return F.normalize(positions, dim=1)
    
    def forward(self, x):
        batch_size, n_channels, seq_len = x.shape
        
        node_features = x.mean(dim=2, keepdim=True)
        node_features = self.node_embedding(node_features.transpose(1, 2))
        
        # Construct dynamic adjacency matrix
        edge_indices = []
        edge_weights = []
        
        for i in range(n_channels):
            for j in range(i+1, n_channels):
                edge_input = torch.cat([node_features[:, i], node_features[:, j]], dim=1)
                edge_weight = self.edge_predictor(edge_input)
                
                if edge_weight.mean() > 0.5:
                    edge_indices.extend([[i, j], [j, i]])
                    edge_weights.extend([edge_weight.squeeze(), edge_weight.squeeze()])
        
        if not edge_indices:
            edge_indices = [[i, j] for i in range(n_channels) for j in range(n_channels) if i != j]
            edge_weights = [torch.ones(batch_size, 1, device=x.device) for _ in edge_indices]
        
        edge_index = torch.tensor(edge_indices, device=x.device).t().contiguous()
        edge_attr = torch.stack(edge_weights, dim=0).transpose(0, 1)
        
        # Graph convolution
        graph_output = node_features
        for gat_layer in self.graph_attention_layers:
            batch_outputs = []
            for b in range(batch_size):
                out = gat_layer(graph_output[b], edge_index)
                batch_outputs.append(out)
            graph_output = torch.stack(batch_outputs, dim=0)
            graph_output = F.gelu(graph_output)
        
        graph_output = self.graph_norm(graph_output)
        spatial_weights = torch.sigmoid(self.output_proj(graph_output))
        
        enhanced_signal = torch.bmm(spatial_weights, x.transpose(1, 2)).transpose(1, 2)
        
        return enhanced_signal + x

class EEGTransformerBlock(nn.Module):
    """Transformer with EEG-specific positional encoding"""
    
    def __init__(self, d_model=256, n_heads=8, d_ff=1024, seq_len=3200, n_channels=32):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.n_channels = n_channels
        
        self.temporal_pos_encoding = nn.Parameter(torch.randn(1, seq_len, d_model))
        self.channel_pos_encoding = nn.Parameter(torch.randn(1, n_channels, d_model))
        
        self.attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.1)
        self.norm1 = nn.LayerNorm(d_model)
        
        self.cross_attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.1)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ff, d_model),
            nn.Dropout(0.1)
        )
        self.norm3 = nn.LayerNorm(d_model)
        
    def forward(self, x):
        batch_size, n_channels, seq_len = x.shape
        
        if x.size(1) != self.d_model:
            x = F.adaptive_avg_pool1d(x, self.d_model)
        
        x = x.transpose(1, 2)
        x = x + self.temporal_pos_encoding[:, :seq_len, :x.size(-1)]
        
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        
        # Cross-channel attention
        x_chan = x.transpose(1, 2)
        if x_chan.size(1) <= self.n_channels:
            x_chan = x_chan + self.channel_pos_encoding[:, :x_chan.size(1), :x_chan.size(-1)]
        
        cross_out, _ = self.cross_attention(x_chan, x_chan, x_chan)
        x_chan = self.norm2(x_chan + cross_out)
        x = x_chan.transpose(1, 2)
        
        # Feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm3(x + ff_out)
        
        return x.transpose(1, 2)

class SpectralAttentionBlock(nn.Module):
    """Frequency domain attention mechanism"""
    
    def __init__(self, n_channels=32, n_freqs=64):
        super().__init__()
        self.n_freqs = n_freqs
        
        self.spectral_conv = nn.Conv1d(n_channels * 2, n_channels, kernel_size=1)
        self.freq_attention = nn.MultiheadAttention(n_channels, 8, batch_first=True)
        self.norm = nn.LayerNorm(n_channels)
        
    def forward(self, x):
        # Apply FFT
        X_fft = torch.fft.fft(x, dim=2)
        X_real_imag = torch.cat([X_fft.real, X_fft.imag], dim=1)
        
        X_spec = self.spectral_conv(X_real_imag)
        
        X_spec = X_spec.transpose(1, 2)
        attn_out, _ = self.freq_attention(X_spec, X_spec, X_spec)
        X_spec = self.norm(X_spec + attn_out)
        
        return X_spec.transpose(1, 2) + x

class ResidualDenseBlock(nn.Module):
    """Residual dense connections for feature reuse"""
    
    def __init__(self, in_channels, growth_rate=32, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            in_ch = in_channels + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.BatchNorm1d(in_ch),
                nn.GELU(),
                nn.Conv1d(in_ch, growth_rate, kernel_size=3, padding=1)
            ))
        
        self.transition = nn.Conv1d(in_channels + num_layers * growth_rate, in_channels, kernel_size=1)
        
    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_feature = layer(torch.cat(features, dim=1))
            features.append(new_feature)
        
        concatenated = torch.cat(features, dim=1)
        output = self.transition(concatenated)
        return output + x

class MultiScaleTemporalBlock(nn.Module):
    """Multi-scale temporal processing with dilated convolutions"""
    
    def __init__(self, channels, scales=[1, 2, 4, 8]):
        super().__init__()
        self.scales = scales
        self.dilated_convs = nn.ModuleList([
            nn.Conv1d(channels, channels // len(scales), kernel_size=3, 
                     dilation=scale, padding=scale) for scale in scales
        ])
        self.fusion = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.BatchNorm1d(channels)
        
    def forward(self, x):
        scale_outputs = []
        for conv in self.dilated_convs:
            scale_outputs.append(conv(x))
        
        concatenated = torch.cat(scale_outputs, dim=1)
        fused = self.fusion(concatenated)
        return self.norm(fused + x)

class AdaptivePoolingBlock(nn.Module):
    """Adaptive pooling for multi-resolution features"""
    
    def __init__(self, channels, pool_sizes=[1, 2, 4, 8]):
        super().__init__()
        self.pool_sizes = pool_sizes
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool1d(size) for size in pool_sizes
        ])
        self.fusion = nn.Conv1d(channels * len(pool_sizes), channels, kernel_size=1)
        
    def forward(self, x):
        original_size = x.size(2)
        pooled_features = []
        
        for pool in self.pools:
            pooled = pool(x)
            if pooled.size(2) != original_size:
                pooled = F.interpolate(pooled, size=original_size, mode='linear', align_corners=False)
            pooled_features.append(pooled)
        
        concatenated = torch.cat(pooled_features, dim=1)
        fused = self.fusion(concatenated)
        return fused + x

class CrossModalAttentionBlock(nn.Module):
    """Cross-modal attention between different feature representations"""
    
    def __init__(self, channels):
        super().__init__()
        self.query_proj = nn.Linear(channels, channels)
        self.key_proj = nn.Linear(channels, channels)
        self.value_proj = nn.Linear(channels, channels)
        self.cross_attention = nn.MultiheadAttention(channels, 8, batch_first=True)
        self.norm = nn.LayerNorm(channels)
        
    def forward(self, x):
        B, C, T = x.shape
        
        temporal_view = x.transpose(1, 2)
        spatial_view = x.mean(dim=2, keepdim=True).repeat(1, 1, T).transpose(1, 2)
        
        attn_out, _ = self.cross_attention(temporal_view, spatial_view, spatial_view)
        output = self.norm(temporal_view + attn_out)
        
        return output.transpose(1, 2)

class UncertaintyGatedBlock(nn.Module):
    """Uncertainty-aware gating mechanism"""
    
    def __init__(self, channels):
        super().__init__()
        self.uncertainty_predictor = nn.Sequential(
            nn.Conv1d(channels, channels // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.feature_gate = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GELU()
        )
        
    def forward(self, x):
        uncertainty = self.uncertainty_predictor(x)
        gated_features = self.feature_gate(x)
        return x + gated_features * uncertainty

class MemoryAugmentedBlock(nn.Module):
    """External memory for storing prototypical patterns"""
    
    def __init__(self, channels, memory_size=128):
        super().__init__()
        self.memory_size = memory_size
        self.memory_bank = nn.Parameter(torch.randn(memory_size, channels))
        self.query_proj = nn.Linear(channels, channels)
        self.memory_attention = nn.MultiheadAttention(channels, 8, batch_first=True)
        
    def forward(self, x):
        B, C, T = x.shape
        
        queries = x.mean(dim=2)
        queries = self.query_proj(queries).unsqueeze(1)
        
        memory = self.memory_bank.unsqueeze(0).repeat(B, 1, 1)
        attended, _ = self.memory_attention(queries, memory, memory)
        
        memory_enhanced = attended.repeat(1, T, 1).transpose(1, 2)
        
        return x + memory_enhanced

class MetaLearningBlock(nn.Module):
    """Meta-learning for cross-subject adaptation"""
    
    def __init__(self, channels, n_subjects=40):
        super().__init__()
        self.subject_embeddings = nn.Embedding(n_subjects, channels)
        self.meta_conv = nn.Conv1d(channels * 2, channels, kernel_size=1)
        self.adaptation_gate = nn.Sequential(
            nn.Conv1d(channels, channels // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x, subject_id=None):
        if subject_id is not None:
            subj_emb = self.subject_embeddings(subject_id)
            subj_emb = subj_emb.unsqueeze(-1).repeat(1, 1, x.size(2))
            
            combined = torch.cat([x, subj_emb], dim=1)
            adapted = self.meta_conv(combined)
            
            gate = self.adaptation_gate(adapted)
            return x + adapted * gate
        else:
            return x

class FeaturePyramidBlock(nn.Module):
    """Feature pyramid for multi-scale fusion"""
    
    def __init__(self, channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size=1) for _ in range(4)
        ])
        self.output_convs = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size=3, padding=1) for _ in range(4)
        ])
        
    def forward(self, x):
        features = []
        current = x
        
        for i, (lateral, output) in enumerate(zip(self.lateral_convs, self.output_convs)):
            if i > 0:
                current = F.avg_pool1d(current, kernel_size=2, stride=2)
            
            lateral_feat = lateral(current)
            output_feat = output(lateral_feat)
            features.append(output_feat)
        
        # Upsample and combine features
        combined = features[0]
        for i in range(1, len(features)):
            upsampled = F.interpolate(features[i], size=combined.size(2), mode='linear', align_corners=False)
            combined = combined + upsampled
        
        return combined

class MultiTaskHead(nn.Module):
    """Multi-task classification heads with uncertainty weighting"""
    
    def __init__(self, in_channels, n_classes_dict):
        super().__init__()
        self.tasks = list(n_classes_dict.keys())
        self.n_classes_dict = n_classes_dict
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.feature_dim = in_channels
        
        # Task-specific heads
        self.task_heads = nn.ModuleDict()
        for task, n_classes in n_classes_dict.items():
            self.task_heads[task] = nn.Sequential(
                nn.Linear(self.feature_dim, self.feature_dim // 2),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(self.feature_dim // 2, self.feature_dim // 4),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(self.feature_dim // 4, n_classes)
            )
        
        self.log_vars = nn.Parameter(torch.zeros(len(self.tasks)))
        
    def forward(self, x):
        pooled = self.global_pool(x).squeeze(-1)
        
        predictions = {}
        for task in self.tasks:
            predictions[task] = self.task_heads[task](pooled)
        
        return predictions, self.log_vars

class NHMTArchitecture(nn.Module):
    """
    NeuroHierarch-Mamba-GCN-Transformer (NHMT) Architecture
    Hierarchical neural network for multi-task EEG classification
    """
    
    def __init__(self, 
                 n_channels=32, 
                 seq_len=3200, 
                 base_channels=64,
                 n_classes_dict={'cognitive_4class': 4, 'stress_binary': 2, 'workload_3class': 3, 'domain_3class': 3}):
        super().__init__()
        
        self.n_channels = n_channels
        self.seq_len = seq_len
        self.base_channels = base_channels
        
        # Core processing blocks
        self.preprocessor = LearnableEEGPreprocessor(n_channels, seq_len)
        self.fractal_conv = FractalConvBlock(n_channels, base_channels)
        self.mamba = MambaBlock(base_channels)
        self.graph_block = DynamicGraphBlock(n_channels, base_channels)
        self.transformer = EEGTransformerBlock(base_channels, n_heads=8, seq_len=seq_len, n_channels=n_channels)
        
        # Specialized processing blocks
        self.spectral_attention = SpectralAttentionBlock(base_channels)
        self.residual_dense = ResidualDenseBlock(base_channels)
        self.multiscale_temporal = MultiScaleTemporalBlock(base_channels)
        self.adaptive_pooling = AdaptivePoolingBlock(base_channels)
        self.cross_modal = CrossModalAttentionBlock(base_channels)
        
        # Advanced processing blocks
        self.uncertainty_gate = UncertaintyGatedBlock(base_channels)
        self.memory_augmented = MemoryAugmentedBlock(base_channels)
        self.meta_learning = MetaLearningBlock(base_channels)
        self.feature_pyramid = FeaturePyramidBlock(base_channels)
        self.multitask_head = MultiTaskHead(base_channels, n_classes_dict)
        
        self.global_residual_weight = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x, subject_id=None, return_features=False):
        """
        Forward pass through NHMT architecture
        
        Args:
            x: Input EEG data (batch_size, channels, time)
            subject_id: Subject IDs for meta-learning (optional)
            return_features: Whether to return intermediate features
            
        Returns:
            predictions: Dictionary of task predictions
            log_vars: Uncertainty parameters for loss weighting
            features: Intermediate features (if return_features=True)
        """
        features = {}
        original_input = x
        
        # Core processing
        x, artifact_mask = self.preprocessor(x)
        features['preprocessed'] = x
        
        x = self.fractal_conv(x)
        features['fractal'] = x
        
        x_seq = x.transpose(1, 2)
        x_seq = self.mamba(x_seq)
        x = x_seq.transpose(1, 2)
        features['mamba'] = x
        
        x = self.graph_block(x)
        features['graph'] = x
        
        x = self.transformer(x)
        features['transformer'] = x
        
        # Global residual connection
        if x.shape == original_input.shape:
            x = x + self.global_residual_weight * original_input
        
        # Specialized processing
        x = self.spectral_attention(x)
        x = self.residual_dense(x)
        x = self.multiscale_temporal(x)
        x = self.adaptive_pooling(x)
        x = self.cross_modal(x)
        
        # Advanced processing
        x = self.uncertainty_gate(x)
        x = self.memory_augmented(x)
        x = self.meta_learning(x, subject_id)
        x = self.feature_pyramid(x)
        
        # Final classification
        predictions, log_vars = self.multitask_head(x)
        
        if return_features:
            return predictions, log_vars, features
        else:
            return predictions, log_vars

class MultiTaskLoss(nn.Module):
    """Uncertainty-weighted multi-task loss function"""
    
    def __init__(self, task_types):
        super().__init__()
        self.task_types = task_types
        
    def forward(self, predictions, targets, log_vars):
        total_loss = 0
        individual_losses = {}
        
        for i, (task, pred) in enumerate(predictions.items()):
            if task in targets:
                task_loss = F.cross_entropy(pred, targets[task])
                
                precision = torch.exp(-log_vars[i])
                weighted_loss = precision * task_loss + log_vars[i]
                
                total_loss += weighted_loss
                individual_losses[task] = task_loss.item()
        
        return total_loss, individual_losses

class SAM40Dataset(torch.utils.data.Dataset):
    """Dataset class for SAM40 EEG data"""
    
    def __init__(self, data_dir, subjects=None, tasks=None, trials=None):
        self.data_dir = data_dir
        self.subjects = subjects or list(range(1, 41))
        self.tasks = tasks or ['Relax', 'Arithmetic', 'Stroop', 'Mirror_image']
        self.trials = trials or [1, 2, 3]
        
        self.task_to_label = {
            'Relax': 0, 'Arithmetic': 1, 'Stroop': 2, 'Mirror_image': 3
        }
        
        self.files = self._collect_files()
        
    def _collect_files(self):
        files = []
        for subject in self.subjects:
            for task in self.tasks:
                for trial in self.trials:
                    filename = f"{task}_sub_{subject}_trial{trial}.mat"
                    filepath = os.path.join(self.data_dir, filename)
                    if os.path.exists(filepath):
                        files.append({
                            'path': filepath,
                            'subject': subject,
                            'task': task,
                            'trial': trial,
                            'cognitive_4class': self.task_to_label[task],
                            'stress_binary': 1 if task != 'Relax' else 0,
                            'workload_3class': 0 if task == 'Relax' else (1 if task in ['Stroop', 'Mirror_image'] else 2),
                            'domain_3class': 0 if task == 'Relax' else (1 if task == 'Arithmetic' else 2)
                        })
        return files
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        file_info = self.files[idx]
        
        data = sio.loadmat(file_info['path'])
        eeg_data = data['Clean_data'].astype(np.float32)
        
        labels = {
            'cognitive_4class': file_info['cognitive_4class'],
            'stress_binary': file_info['stress_binary'],
            'workload_3class': file_info['workload_3class'],
            'domain_3class': file_info['domain_3class']
        }
        
        return {
            'data': torch.from_numpy(eeg_data),
            'labels': labels,
            'subject_id': file_info['subject'] - 1
        }

def train_nhmt_model():
    """Training loop for NHMT architecture"""
    
    model = NHMTArchitecture(
        n_channels=32, 
        seq_len=3200, 
        base_channels=64,
        n_classes_dict={'cognitive_4class': 4, 'stress_binary': 2, 'workload_3class': 3, 'domain_3class': 3}
    )
    
    criterion = MultiTaskLoss(['cognitive_4class', 'stress_binary', 'workload_3class', 'domain_3class'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    dataset = SAM40Dataset('/kaggle/input/stress/filtered_data/')
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)
    
    model.train()
    for epoch in range(10):
        total_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            data = batch['data']
            labels = batch['labels']
            subject_ids = batch['subject_id']
            
            targets = {
                task: torch.tensor([labels[task][i] for i in range(len(labels[task]))])
                for task in labels.keys()
            }
            
            predictions, log_vars = model(data, subject_ids)
            loss, individual_losses = criterion(predictions, targets, log_vars)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")
                print(f"Individual losses: {individual_losses}")
        
        print(f"Epoch {epoch} completed, Average Loss: {total_loss/len(dataloader):.4f}")