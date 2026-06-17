import torch
from torchvision.ops import roi_align

def video_roi_align_3d(features, roi_box_batched, spatial_scale, output_size=(7, 7)):
    """
    
        
        Tensor [B, N, T, h, w, C]
    """
    B, C, T, H, W = features.shape
    device = features.device

    if roi_box_batched.dim() == 3:
        rois_3d = roi_box_batched.unsqueeze(1).repeat(1, T, 1, 1)
    elif roi_box_batched.dim() == 4:
        rois_3d = roi_box_batched
    else:
        raise ValueError(f"Unsupported roi_box_batched dimension: {roi_box_batched.dim()}")

    N = rois_3d.shape[2]

    # [B, C, T, H, W] -> [B, T, C, H, W] -> [B*T, C, H, W]
    feat_reshaped = features.permute(0, 2, 1, 3, 4).flatten(0, 1)

    
    batch_offsets = torch.arange(B, device=device).view(B, 1, 1) * T
    time_offsets = torch.arange(T, device=device).view(1, T, 1)
    
    combined_indices = (batch_offsets + time_offsets).unsqueeze(-1).expand(B, T, N, 1).to(torch.float32)
    
    rois_final = torch.cat([combined_indices, rois_3d], dim=-1).flatten(0, 2)

    # [B*T*N, C, h, w]
    pooled_feat = roi_align(
        feat_reshaped, 
        rois_final, 
        output_size=output_size, 
        spatial_scale=spatial_scale, 
        sampling_ratio=2, 
        aligned=True
    )

    output = pooled_feat.view(B, T, N, C, *output_size)
    
    # B(0), N(2), T(1), h(4), w(5), C(3)
    output = output.permute(0, 2, 1, 4, 5, 3).contiguous()

    return output

def multi_scale_video_roi_align_3d_keyframe(
    features: list,                 # List of [B, C_i, T, H_i, W_i]
    roi_box_batched: torch.Tensor,
    spatial_scales: list,
    output_size=(1, 1),
    keyframe_idx=None,
):
    """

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

        kf = keyframe_idx if keyframe_idx is not None else T // 2
        assert 0 <= kf < T

        key_feat = feat[:, :, kf]  # [B, C, H, W]

        # batch index
        batch_idx = (
            torch.arange(B, device=device)[:, None]
            .expand(B, N)
            .reshape(-1, 1)
        )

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
            spatial_scale=scale,
            sampling_ratio=2,
            aligned=True,
        )  # [B*N, C, h, w]

        roi_feat = roi_feat.view(B, N, C, *output_size)
        roi_feat = roi_feat.unsqueeze(2)          # [B, N, 1, C, h, w]
        roi_feat = roi_feat.permute(0, 1, 2, 4, 5, 3).contiguous()
        # -> [B, N, 1, h, w, C]

        multi_scale_roi.append(roi_feat)

    return torch.cat(multi_scale_roi, dim=-1)
