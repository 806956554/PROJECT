from collections import OrderedDict
from mmcv.cnn import ConvModule
import torch.nn as nn
import torch
import numpy as np
from torch import Tensor
import torch.nn.functional as F
from mmcv.runner import BaseModule
from einops import rearrange
from mmrotate.models.builder import ROTATED_BACKBONES
class DenseBlock(nn.Module):
    def __init__(self, input_num, num1, num2, rate, drop_out):
        super(DenseBlock, self).__init__()

        # C: 2048 --> 512 --> 256
        self.conv1x1 = nn.Conv2d(in_channels=input_num, out_channels=num1, kernel_size=1)
        self.ConvGN = nn.GroupNorm(num_groups=32, num_channels=num1)
        self.relu1 = nn.ReLU(inplace=True)
        self.dilaconv = nn.Conv2d(in_channels=num1, out_channels=num2, kernel_size=3, padding=1 * rate, dilation=rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p=drop_out)

    def forward(self, x):
        x = self.ConvGN(self.conv1x1(x))
        x = self.relu1(x)
        x = self.dilaconv(x)
        x = self.relu2(x)
        x = self.drop(x)
        return x


class DenseAPP(nn.Module):
    def __init__(self, num_channels=2048):
        super(DenseAPP, self).__init__()
        self.drop_out = 0.1
        self.channels1 = 512
        self.channels2 = 256
        self.num_channels = num_channels
        self.aspp3 = DenseBlock(self.num_channels, num1=self.channels1, num2=self.channels2, rate=3,
                                drop_out=self.drop_out)
        self.aspp6 = DenseBlock(self.num_channels + self.channels2 * 1, num1=self.channels1, num2=self.channels2,
                                rate=6,
                                drop_out=self.drop_out)
        self.aspp12 = DenseBlock(self.num_channels + self.channels2 * 2, num1=self.channels1, num2=self.channels2,
                                 rate=12,
                                 drop_out=self.drop_out)
        self.aspp18 = DenseBlock(self.num_channels + self.channels2 * 3, num1=self.channels1, num2=self.channels2,
                                 rate=18,
                                 drop_out=self.drop_out)
        self.aspp24 = DenseBlock(self.num_channels + self.channels2 * 4, num1=self.channels1, num2=self.channels2,
                                 rate=24,
                                 drop_out=self.drop_out)
        self.conv1x1 = nn.Conv2d(in_channels=5*self.channels2, out_channels=256, kernel_size=1)
        self.ConvGN = nn.GroupNorm(num_groups=32, num_channels=256)

    def forward(self, feature):
        aspp3 = self.aspp3(feature)
        feature = torch.cat((aspp3, feature), dim=1)
        aspp6 = self.aspp6(feature)
        feature = torch.cat((aspp6, feature), dim=1)
        aspp12 = self.aspp12(feature)
        feature = torch.cat((aspp12, feature), dim=1)
        aspp18 = self.aspp18(feature)
        feature = torch.cat((aspp18, feature), dim=1)
        aspp24 = self.aspp24(feature)

        x = torch.cat((aspp3, aspp6, aspp12, aspp18, aspp24), dim=1)
        out = self.ConvGN(self.conv1x1(x))
        return out

# ------------------------------------------------------------------#
# Spatial Dependency Perception Module SDP
# ------------------------------------------------------------------#
class SDP(BaseModule):#与高层信息对齐
    def __init__(self,
                 dim=256,
                 inter_dim=None,
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super(SDP, self).__init__(init_cfg)
        self.inter_dim = inter_dim
        if self.inter_dim == None:
            self.inter_dim = dim
        self.conv_q = nn.Sequential(
            *[ConvModule(dim, self.inter_dim, 1, padding=0, bias=False), nn.GroupNorm(32, self.inter_dim)])
        self.conv_k = nn.Sequential(
            *[ConvModule(dim, self.inter_dim, 1, padding=0, bias=False), nn.GroupNorm(32, self.inter_dim)])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x_low, x_high, patch_size):
        b_, _, h_, w_ = x_low.size()
        q = rearrange(self.conv_q(x_low), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        q = q.transpose(1, 2)  # 1,4096,128
        k = rearrange(self.conv_k(x_high), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        attn = torch.matmul(q, k)  # 1, 4096, 1024
        attn = attn / np.power(self.inter_dim, 0.5)
        attn = self.softmax(attn)
        v = k.transpose(1, 2)  # 1, 1024, 128
        output = torch.matmul(attn, v)  # 1, 4096, 128
        output = rearrange(output.transpose(1, 2).contiguous(), '(b h w) c (p1 p2) -> b c (h p1) (w p2)',
                           p1=patch_size[0], p2=patch_size[1], h=h_ // patch_size[0], w=w_ // patch_size[1])
        return output + x_low


# ------------------------------------------------------------------#
# Improved Version of Spatial Dependency Perception Module SDP
# 2025 03 15 szc
# ------------------------------------------------------------------#
class SDP_Improved(BaseModule):
    def __init__(self,
                 dim=256,
                 inter_dim=None,
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super(SDP_Improved, self).__init__(init_cfg)
        self.inter_dim = inter_dim
        if self.inter_dim == None:
            self.inter_dim = dim
        self.conv_q = nn.Sequential(
            *[ConvModule(dim, self.inter_dim, 3, padding=1, bias=False), nn.GroupNorm(32, self.inter_dim)])
        self.conv_k = nn.Sequential(
            *[ConvModule(dim, self.inter_dim, 3, padding=1, bias=False), nn.GroupNorm(32, self.inter_dim)])
        self.conv = nn.Sequential(*[ConvModule(self.inter_dim, dim, 3, padding=1, bias=False), nn.GroupNorm(32, dim)])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x_low, x_high, patch_size):
        b_, _, h_, w_ = x_low.size()
        q = rearrange(self.conv_q(x_low), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        q = q.transpose(1, 2)  # 1,4096,128
        k = rearrange(self.conv_k(x_high), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)', p1=patch_size[0], p2=patch_size[1])
        attn = torch.matmul(q, k)  # 1, 4096, 1024
        attn = attn / np.power(self.inter_dim, 0.5)
        attn = self.softmax(attn)
        v = k.transpose(1, 2)  # 1, 1024, 128
        output = torch.matmul(attn, v)  # 1, 4096, 128
        output = rearrange(output.transpose(1, 2).contiguous(), '(b h w) c (p1 p2) -> b c (h p1) (w p2)',
                           p1=patch_size[0], p2=patch_size[1], h=h_ // patch_size[0], w=w_ // patch_size[1])
        output = self.conv(output + x_low)
        return output

@ROTATED_BACKBONES.register_module()
class CEM_PAFPN_SDP(BaseModule):
    def __init__(self, in_channels_list,
                 out_channels,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=None):
        super().__init__()
        self.dense = DenseAPP(num_channels=in_channels_list[-1])
        # 用来调整resnet特征矩阵(layer1,2,3,4)的channel（kernel_size=1）
        self.inner_blocks = nn.ModuleList()
        # 对调整后的特征矩阵使用3x3的卷积核来得到对应的预测特征矩阵
        self.layer_blocks = nn.ModuleList()
        for in_channels in in_channels_list:
            if in_channels == 0:
                continue
            inner_block_module = nn.Conv2d(in_channels, out_channels, 1)
            layer_block_module = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.inner_blocks.append(inner_block_module)
            self.layer_blocks.append(layer_block_module)

        # initialize parameters now to avoid modifying the initialization of top_blocks
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                nn.init.constant_(m.bias, 0)

        self.extra_blocks = True
        self.downsample_convs = nn.ModuleList()
        self.pafpn_convs = nn.ModuleList()
        for i in range(1, 4):
            d_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                stride=2,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)
            pafpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)
            self.downsample_convs.append(d_conv)
            self.pafpn_convs.append(pafpn_conv)

###########################################################################################
        def interpolate(input):
            up_mode = 'nearest'
            return F.interpolate(input, scale_factor=2, mode='nearest',
                                 align_corners=False if up_mode == 'bilinear' else None)

        self.fpn_upsample = interpolate
        self.CrossAtten_p4_p3 = SDP(dim=out_channels)
        self.CrossAtten_p3_p2 = SDP(dim=out_channels)
        self.CrossAtten_p2_p1 = SDP(dim=out_channels)
##########################################################################################
    def get_result_from_inner_blocks(self, x: Tensor, idx: int) -> Tensor:
        """
        This is equivalent to self.inner_blocks[idx](x),
        but torchscript doesn't support this yet
        """
        num_blocks = len(self.inner_blocks)
        if idx < 0:
            idx += num_blocks
        i = 0
        out = x
        for module in self.inner_blocks:
            if i == idx:
                out = module(x)
            i += 1
        return out

    def get_result_from_layer_blocks(self, x: Tensor, idx: int) -> Tensor:
        """
        This is equivalent to self.layer_blocks[idx](x),
        but torchscript doesn't support this yet
        """
        num_blocks = len(self.layer_blocks)
        if idx < 0:
            idx += num_blocks
        i = 0
        out = x
        for module in self.layer_blocks:
            if i == idx:
                out = module(x)
            i += 1
        return out

    def forward(self, inputs):
        """
        Args:
            inputs (list[Tensor] | tuple[Tensor]):
                Backbone feature maps, e.g. (C2, C3, C4, C5)
        Returns:
            tuple[Tensor]: Feature maps after FPN, e.g. (P2, P3, P4, P5, P6)
        """

        # mmrotate 传进来的是 tuple
        assert isinstance(inputs, (list, tuple))
        x = list(inputs)

        # Dense ASPP 只作用在最后一层 C5
        dense = self.dense(x[-1])                      #CEM模块

        # lateral 1×1
        last_inner = self.get_result_from_inner_blocks(x[-1], -1)

        results = []

        # P5 = Dense(C5) + FPN(C5)
        P5 = dense + self.get_result_from_layer_blocks( last_inner, -1)
        results.append(P5)

###########################################################################################
        laterals = [None]*(len(x)-1)
        for idx in range(len(x) - 2, -1, -1):
            laterals[idx] = self.get_result_from_inner_blocks(x[idx], idx)# 2 1 0进行1*1conv

        _, _, h, w = x[3].size()  # HFP增强特征                 #SDP
        laterals[2] = self.CrossAtten_p4_p3(laterals[2], self.fpn_upsample(last_inner),[h, w])  # 特征对齐
        laterals[1] = self.CrossAtten_p3_p2(laterals[1], self.fpn_upsample(laterals[2]), [h, w])
        laterals[0] = self.CrossAtten_p2_p1(laterals[0], self.fpn_upsample(laterals[1]), [h, w])


        # 自顶向下路径
        for idx in range(len(x) - 2, -1, -1):
            # lateral = self.get_result_from_inner_blocks(x[idx], idx)
            feat_shape = laterals[idx].shape[-2:]
            top_down = F.interpolate(last_inner, size=feat_shape, mode='nearest')
            last_inner = laterals[idx] + top_down
            results.insert(0, self.get_result_from_layer_blocks(last_inner, idx))
###########################################################################################
        used_backbone_levels = 4                     #PAFPN
        for i in range(0, used_backbone_levels - 1):
            results[i + 1] += self.downsample_convs[i](results[i])

        outs = []
        outs.append(results[0])
        outs.extend([
            self.pafpn_convs[i - 1](results[i])
            for i in range(1, used_backbone_levels)
        ])##这一部分没啥用，效果不好没用到，实际还是result的输出


        # 生成额外层（P6）
        if self.extra_blocks is not None:
            results.append(F.max_pool2d(results[-1], kernel_size=1, stride=2))

        # mmdet / mmrotate 要求返回 tuple
        return tuple(results)

