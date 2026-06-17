import torch
from torchvision.ops import roi_align

def video_roi_align_3d(features, roi_box_batched, spatial_scale, output_size=(7, 7)):
    """
    实现 3D RoIAlign，支持空间坐标向特征图尺度的自动缩放。
    
    参数:
        features: Tensor [B, C, T, H, W] - 视频特征图
        roi_box_batched: Tensor [B, N, 4] 或 [B, T, N, 4] - 边界框 (x1, y1, x2, y2)
        spatial_scale: float - 空间缩放比例 (例如：如果特征图是原图的 1/16，则传入 0.0625)
        output_size: tuple (h, w) - 池化后的输出分辨率
        
    返回:
        Tensor [B, N, T, h, w, C]
    """
    B, C, T, H, W = features.shape
    device = features.device

    # 1. 处理 RoI 输入维度：统一转为 [B, T, N, 4]
    if roi_box_batched.dim() == 3:
        # 输入为 [B, N, 4]，沿时间维度 T 复制
        rois_3d = roi_box_batched.unsqueeze(1).repeat(1, T, 1, 1)
    elif roi_box_batched.dim() == 4:
        # 输入已经是 [B, T, N, 4]
        rois_3d = roi_box_batched
    else:
        raise ValueError(f"不支持的 roi_box_batched 维度: {roi_box_batched.dim()}")

    N = rois_3d.shape[2]

    # 2. 准备特征图：将时间维度 T 合并到 Batch 维度
    # [B, C, T, H, W] -> [B, T, C, H, W] -> [B*T, C, H, W]
    feat_reshaped = features.permute(0, 2, 1, 3, 4).flatten(0, 1)

    # 3. 构造 torchvision.ops.roi_align 所需的 [K, 5] 格式 RoIs
    # 第一列是 batch 索引，对应合并后的维度 [0, B*T - 1]
    
    batch_offsets = torch.arange(B, device=device).view(B, 1, 1) * T
    time_offsets = torch.arange(T, device=device).view(1, T, 1)
    
    # 映射得到合并 batch 后的索引 [B, T, N, 1]
    combined_indices = (batch_offsets + time_offsets).unsqueeze(-1).expand(B, T, N, 1).to(torch.float32)
    
    # 拼接索引与坐标 -> [B*T*N, 5]
    rois_final = torch.cat([combined_indices, rois_3d], dim=-1).flatten(0, 2)

    # 4. 执行 RoIAlign
    # 使用传入的 spatial_scale 将原图坐标映射到特征图坐标
    # [B*T*N, C, h, w]
    pooled_feat = roi_align(
        feat_reshaped, 
        rois_final, 
        output_size=output_size, 
        spatial_scale=spatial_scale, 
        sampling_ratio=2, 
        aligned=True
    )

    # 5. 调整形状至目标格式 [B, N, T, h, w, C]
    # 先恢复原始各维度：[B, T, N, C, h, w]
    output = pooled_feat.view(B, T, N, C, *output_size)
    
    # 调整顺序：(B, T, N, C, h, w) -> (B, N, T, h, w, C)
    # B(0), N(2), T(1), h(4), w(5), C(3)
    output = output.permute(0, 2, 1, 4, 5, 3).contiguous()

    return output

def multi_scale_video_roi_align_3d_keyframe(
    features: list,                 # List of [B, C_i, T, H_i, W_i]
    roi_box_batched: torch.Tensor,  # [B, N, 4] 原图像素坐标 (x1,y1,x2,y2)
    spatial_scales: list,           # 每个特征层对应的 1/stride
    output_size=(1, 1),
    keyframe_idx=None,
):
    """
    多尺度关键帧 RoIAlign（Detectron2 / Open-STAD 语义）

    Returns:
        Tensor [B, N, 1, h, w, C_total]
    """
    assert roi_box_batched.dim() == 3
    assert len(features) == len(spatial_scales)

    B, N, _ = roi_box_batched.shape
    device = roi_box_batched.device

    multi_scale_roi = []

    for feat, scale in zip(features, spatial_scales):
        B, C, T, H, W = feat.shape

        # -------- 1. 选择关键帧（不污染外部变量） --------
        kf = keyframe_idx if keyframe_idx is not None else T // 2
        assert 0 <= kf < T

        # -------- 2. 取关键帧特征 --------
        key_feat = feat[:, :, kf]  # [B, C, H, W]

        # -------- 3. 构造 roi_align 所需的 [K, 5] --------
        # batch index
        batch_idx = (
            torch.arange(B, device=device)[:, None]
            .expand(B, N)
            .reshape(-1, 1)
        )

        # 原图像素坐标，直接使用
        rois = roi_box_batched.reshape(-1, 4)

        rois_final = torch.cat(
            [batch_idx.to(rois.dtype), rois],
            dim=1
        )  # [B*N, 5]

        # -------- 4. RoIAlign --------
        roi_feat = roi_align(
            input=key_feat,
            boxes=rois_final,
            output_size=output_size,
            spatial_scale=scale,     # ✅ 唯一的尺度映射
            sampling_ratio=2,
            aligned=True,
        )  # [B*N, C, h, w]

        # -------- 5. 恢复 3D ROI 结构 --------
        roi_feat = roi_feat.view(B, N, C, *output_size)
        roi_feat = roi_feat.unsqueeze(2)          # [B, N, 1, C, h, w]
        roi_feat = roi_feat.permute(0, 1, 2, 4, 5, 3).contiguous()
        # -> [B, N, 1, h, w, C]

        multi_scale_roi.append(roi_feat)

    # -------- 6. 多尺度通道拼接 --------
    return torch.cat(multi_scale_roi, dim=-1)