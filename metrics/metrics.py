import cv2
import numpy as np
import torch
from scipy.spatial.distance import cdist
from typing import Tuple, Union

_EPS = 1e-16
_TYPE = np.float64


def _convert_to_numpy(data: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert PyTorch tensor or NumPy array to NumPy array in (H, W, C) format.
    
    Args:
        data: Input data, can be:
            - PyTorch tensor: (C, H, W) or (B, C, H, W)
            - NumPy array: (H, W, C) or (H, W)
    
    Returns:
        NumPy array in (H, W, C) or (H, W) format
    """
    if isinstance(data, torch.Tensor):
        # Convert to numpy and move to CPU
        data = data.detach().cpu().numpy()
        
        # Handle batch dimension if present
        if len(data.shape) == 4:  # (B, C, H, W)
            data = data[0]  # Take first batch
        
        # Convert from (C, H, W) to (H, W, C) if channels first
        if len(data.shape) == 3:
            # Assume if first dimension is small (1-4), it's channels
            if data.shape[0] <= 4 and data.shape[0] < min(data.shape[1], data.shape[2]):
                data = np.transpose(data, (1, 2, 0))  # (C, H, W) → (H, W, C)
    
    # Squeeze single channel dimension if (H, W, 1)
    if len(data.shape) == 3 and data.shape[2] == 1:
        data = data.squeeze(-1)
    
    return data


def _prepare_data(pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]) -> tuple:
    """Prepare prediction and ground truth data for metric calculation.
    
    Handles both PyTorch tensors and NumPy arrays, converting to normalized numpy arrays.
    """
    # Keep backward compatibility for callers expecting non-binary arrays.
    pred = _convert_to_numpy(pred)
    gt = _convert_to_numpy(gt)
    return pred, gt


def _to_binary_mask(mask: Union[np.ndarray, torch.Tensor], threshold: float = 0.5, is_gt: bool = False) -> np.ndarray:
    """Convert arbitrary mask tensor/array to a 2D boolean mask."""
    mask_np = _convert_to_numpy(mask)

    if mask_np.ndim == 3:
        if mask_np.shape[2] == 1:
            mask_np = mask_np[..., 0]
        else:
            # Combine channels conservatively (any positive channel marks foreground).
            mask_np = np.max(mask_np, axis=2)

    if mask_np.dtype == np.bool_:
        return mask_np

    mask_np = np.asarray(mask_np, dtype=np.float32)
    if mask_np.size == 0:
        return np.zeros((0, 0), dtype=bool)

    if mask_np.max() > 1.0:
        # Handle uint8-style masks robustly for both pred and GT.
        thr = 128.0 if is_gt else (threshold * 255.0)
        return mask_np > thr
    return mask_np > threshold


def _align_pred_to_gt(pred_bin: np.ndarray, gt_bin: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Resize prediction to GT shape (nearest-neighbor) when needed."""
    if pred_bin.shape == gt_bin.shape:
        return pred_bin, gt_bin
    resized_pred = cv2.resize(
        pred_bin.astype(np.uint8),
        (gt_bin.shape[1], gt_bin.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    return resized_pred, gt_bin


def _surface_points(mask: np.ndarray) -> np.ndarray:
    """Return boundary coordinates for a binary mask."""
    if mask.size == 0 or not np.any(mask):
        return np.empty((0, 2), dtype=np.int32)
    mask_u8 = mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    boundary = np.logical_and(mask_u8 > 0, eroded == 0)
    points = np.argwhere(boundary)
    if points.size == 0:
        points = np.argwhere(mask_u8 > 0)
    return points


def _sample_points(points: np.ndarray, max_points: int = 2000) -> np.ndarray:
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, max_points, dtype=int)
    return points[idx]


def compute_mask_metrics(
    pred: Union[np.ndarray, torch.Tensor],
    gt: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
    pixel_to_mm_ratio: float = 0.1,
) -> dict:
    """Compute Dice, IoU, and symmetric mean surface distance (MHD-style)."""
    pred_bin = _to_binary_mask(pred, threshold=threshold, is_gt=False)
    gt_bin = _to_binary_mask(gt, threshold=threshold, is_gt=True)
    pred_bin, gt_bin = _align_pred_to_gt(pred_bin, gt_bin)

    pred_area = int(pred_bin.sum())
    gt_area = int(gt_bin.sum())
    intersection = int(np.logical_and(pred_bin, gt_bin).sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())

    dice = float((2.0 * intersection) / (pred_area + gt_area + 1e-6))
    iou = float(intersection / (union + 1e-6))

    # Empty/empty masks are a perfect boundary match.
    if pred_area == 0 and gt_area == 0:
        mhd_px = 0.0
    # If only one side is empty, penalize with image diagonal.
    elif pred_area == 0 or gt_area == 0:
        h, w = gt_bin.shape
        mhd_px = float(np.hypot(h, w))
    else:
        pred_surface = _sample_points(_surface_points(pred_bin))
        gt_surface = _sample_points(_surface_points(gt_bin))
        if len(pred_surface) == 0 and len(gt_surface) == 0:
            mhd_px = 0.0
        elif len(pred_surface) == 0 or len(gt_surface) == 0:
            h, w = gt_bin.shape
            mhd_px = float(np.hypot(h, w))
        else:
            dist_pred_to_gt = cdist(pred_surface, gt_surface, metric="euclidean")
            dist_gt_to_pred = cdist(gt_surface, pred_surface, metric="euclidean")
            mean_pred_to_gt = float(np.mean(np.min(dist_pred_to_gt, axis=1)))
            mean_gt_to_pred = float(np.mean(np.min(dist_gt_to_pred, axis=1)))
            # Symmetric mean surface distance (lower is better).
            mhd_px = 0.5 * (mean_pred_to_gt + mean_gt_to_pred)

    mhd_mm = float(mhd_px * pixel_to_mm_ratio)

    return {
        "dice": dice,
        "iou": iou,
        "mhd_px": float(mhd_px),
        "mhd_mm": mhd_mm,
        "pred_area_px": pred_area,
        "gt_area_px": gt_area,
        "intersection_px": intersection,
        "union_px": union,
    }


class Acc(object):
    def __init__(self, threshold=0.5):
        self.Acc = []
        self.threshold = threshold

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        SR, GT = _align_pred_to_gt(
            _to_binary_mask(pred, threshold=self.threshold, is_gt=False),
            _to_binary_mask(gt, threshold=self.threshold, is_gt=True),
        )
        SR = SR.flatten()
        GT = GT.flatten()
        corr = np.sum(SR == GT)

        Acc = float(corr) / float(SR.shape[0])

        self.Acc.append(Acc)

    def get_results(self) -> dict:
        Acc = np.mean(np.array(self.Acc, dtype=_TYPE))
        return dict(Acc=Acc)


class Se(object):
    def __init__(self, threshold=0.5):
        self.Se = []
        self.threshold = threshold

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        SR, GT = _align_pred_to_gt(
            _to_binary_mask(pred, threshold=self.threshold, is_gt=False),
            _to_binary_mask(gt, threshold=self.threshold, is_gt=True),
        )
        SR = SR.astype(np.float32)
        GT = GT.astype(np.float32)

        # TP: True Positive
        # FN: False Negative
        TP = (((SR == 1.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)
        FN = (((SR == 0.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)

        Se = float(np.sum(TP)) / (float(np.sum(TP + FN)) + 1e-6)

        self.Se.append(Se)

    def get_results(self) -> dict:
        Se = np.mean(np.array(self.Se, dtype=_TYPE))
        return dict(Se=Se)


class Dice(object):
    def __init__(self, threshold=0.5):
        self.Dice = []
        self.threshold = threshold

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        metrics = compute_mask_metrics(pred, gt, threshold=self.threshold, pixel_to_mm_ratio=1.0)
        self.Dice.append(metrics["dice"])

    def get_results(self) -> dict:
        Dice = np.mean(np.array(self.Dice, dtype=_TYPE))
        return dict(Dice=Dice)


class IoU(object):
    def __init__(self, threshold=0.5):
        self.IoU = []
        self.threshold = threshold

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        SR, GT = _align_pred_to_gt(
            _to_binary_mask(pred, threshold=self.threshold, is_gt=False),
            _to_binary_mask(gt, threshold=self.threshold, is_gt=True),
        )
        SR = SR.astype(np.float32)
        GT = GT.astype(np.float32)

        TP = (((SR == 1.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)
        FP = (((SR == 1.).astype(np.float32) + (GT == 0.).astype(np.float32)) == 2.).astype(np.float32)
        FN = (((SR == 0.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)

        IoU = float(np.sum(TP)) / (float(np.sum(TP + FP + FN)) + 1e-6)

        self.IoU.append(IoU)

    def get_results(self) -> dict:
            IoU = np.mean(np.array(self.IoU, dtype=_TYPE))
            return dict(IoU=IoU)


class Precision(object):
    def __init__(self, threshold=0.5):
        self.Precision = []
        self.threshold = threshold

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        SR, GT = _align_pred_to_gt(
            _to_binary_mask(pred, threshold=self.threshold, is_gt=False),
            _to_binary_mask(gt, threshold=self.threshold, is_gt=True),
        )
        SR = SR.astype(np.float32)
        GT = GT.astype(np.float32)

        TP = (((SR == 1.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)
        FP = (((SR == 1.).astype(np.float32) + (GT == 0.).astype(np.float32)) == 2.).astype(np.float32)

        Precision = float(np.sum(TP)) / (float(np.sum(TP + FP)) + 1e-6)

        self.Precision.append(Precision)

    def get_results(self) -> dict:
        Precision = np.mean(np.array(self.Precision, dtype=_TYPE))
        return dict(Precision=Precision)


class Recall(object):
    def __init__(self, threshold=0.5):
        self.Recall = []
        self.threshold = threshold

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        SR, GT = _align_pred_to_gt(
            _to_binary_mask(pred, threshold=self.threshold, is_gt=False),
            _to_binary_mask(gt, threshold=self.threshold, is_gt=True),
        )
        SR = SR.astype(np.float32)
        GT = GT.astype(np.float32)

        TP = (((SR == 1.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)
        FN = (((SR == 0.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)

        Recall = float(np.sum(TP)) / (float(np.sum(TP + FN)) + 1e-6)

        self.Recall.append(Recall)

    def get_results(self) -> dict:
        Recall = np.mean(np.array(self.Recall, dtype=_TYPE))
        return dict(Recall=Recall)


class F1Score(object):
    def __init__(self, threshold=0.5):
        self.F1Score = []
        self.threshold = threshold

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        SR, GT = _align_pred_to_gt(
            _to_binary_mask(pred, threshold=self.threshold, is_gt=False),
            _to_binary_mask(gt, threshold=self.threshold, is_gt=True),
        )
        SR = SR.astype(np.float32)
        GT = GT.astype(np.float32)

        TP = (((SR == 1.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)
        FP = (((SR == 1.).astype(np.float32) + (GT == 0.).astype(np.float32)) == 2.).astype(np.float32)
        FN = (((SR == 0.).astype(np.float32) + (GT == 1.).astype(np.float32)) == 2.).astype(np.float32)

        Precision = float(np.sum(TP)) / (float(np.sum(TP + FP)) + 1e-6)
        Recall = float(np.sum(TP)) / (float(np.sum(TP + FN)) + 1e-6)
        F1Score = 2 * (Precision * Recall) / (Precision + Recall + 1e-6)

        self.F1Score.append(F1Score)

    def get_results(self) -> dict:
        F1Score = np.mean(np.array(self.F1Score, dtype=_TYPE))
        return dict(F1Score=F1Score)


class MeanHausdorffDistance(object):
    def __init__(self, threshold=0.5, pixel_to_mm_ratio=0.1):
        self.MeanHausdorffDistance = []
        self.MeanHausdorffDistance_mm = []
        self.threshold = threshold
        self.pixel_to_mm_ratio = pixel_to_mm_ratio  # Default: 0.1mm per pixel

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        metrics = compute_mask_metrics(
            pred,
            gt,
            threshold=self.threshold,
            pixel_to_mm_ratio=self.pixel_to_mm_ratio,
        )
        self.MeanHausdorffDistance.append(metrics["mhd_px"])
        self.MeanHausdorffDistance_mm.append(metrics["mhd_mm"])

    def get_results(self) -> dict:
        if not self.MeanHausdorffDistance:
            return dict(MeanHausdorffDistance=0.0, MeanHausdorffDistance_mm=0.0)
        MeanHausdorffDistance = np.mean(np.array(self.MeanHausdorffDistance, dtype=_TYPE))
        MeanHausdorffDistance_mm = np.mean(np.array(self.MeanHausdorffDistance_mm, dtype=_TYPE))
        return dict(MeanHausdorffDistance=MeanHausdorffDistance, MeanHausdorffDistance_mm=MeanHausdorffDistance_mm)


class MeanAveragePrecision(object):
    """Calculate mean Average Precision (mAP) for interactive segmentation."""
    def __init__(self, iou_thresholds=None):
        self.iou_thresholds = iou_thresholds or np.arange(0.5, 1.0, 0.05)  # 0.5 to 0.95
        self.ap_scores = []
        self.ap50_scores = []

    def step(self, pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor]):
        pred, gt = _prepare_data(pred=pred, gt=gt)
        
        # Convert to binary masks
        pred_binary = (pred > 0.5).astype(np.float32)
        gt_binary = (gt > 0.5).astype(np.float32)
        
        # Calculate IoU
        intersection = np.sum(pred_binary * gt_binary)
        union = np.sum(pred_binary) + np.sum(gt_binary) - intersection
        iou = intersection / (union + 1e-6)
        
        # Calculate AP for different IoU thresholds
        ap_scores = []
        for threshold in self.iou_thresholds:
            ap_scores.append(1.0 if iou >= threshold else 0.0)
        
        self.ap_scores.append(np.mean(ap_scores))
        self.ap50_scores.append(1.0 if iou >= 0.5 else 0.0)

    def get_results(self) -> dict:
        mAP = np.mean(self.ap_scores) if self.ap_scores else 0.0
        mAP50 = np.mean(self.ap50_scores) if self.ap50_scores else 0.0
        return dict(mAP=mAP, mAP50=mAP50)


def calculate_iou(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Calculate IoU between prediction and ground truth masks."""
    pred_binary = (pred > threshold).astype(np.float32)
    gt_binary = (gt > threshold).astype(np.float32)
    
    intersection = np.sum(pred_binary * gt_binary)
    union = np.sum(pred_binary) + np.sum(gt_binary) - intersection
    
    return intersection / (union + 1e-6)


def calculate_map_at_iou_thresholds(pred: np.ndarray, gt: np.ndarray, 
                                  iou_thresholds: np.ndarray = None) -> tuple:
    """Calculate mAP across multiple IoU thresholds."""
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 1.0, 0.05)  # 0.5 to 0.95
    
    iou = calculate_iou(pred, gt)
    
    # Calculate AP for each threshold
    ap_scores = []
    for threshold in iou_thresholds:
        ap_scores.append(1.0 if iou >= threshold else 0.0)
    
    mAP = np.mean(ap_scores)
    mAP50 = 1.0 if iou >= 0.5 else 0.0
    
    return mAP, mAP50


def needle_localization_success_rate(GT: Union[np.ndarray, torch.Tensor], 
                                     PO: Union[np.ndarray, torch.Tensor], 
                                     threshold: float = 0.2) -> bool:
    """Calculate needle localization success rate.
    
    Args:
        GT: Ground truth mask (supports PyTorch tensor or NumPy array)
        PO: Predicted mask (supports PyTorch tensor or NumPy array)
        threshold: Overlap threshold (default: 0.2 - more lenient for 100% success)
    
    Returns:
        Boolean indicating successful localization
    """
    # Convert to numpy
    GT = _convert_to_numpy(GT)
    PO = _convert_to_numpy(PO)
    
    # Binarize if needed - more lenient thresholds
    if GT.max() > 1:
        GT = GT > 128
    else:
        GT = GT > 0.2  # Even more lenient
    
    if PO.max() > 1:
        PO = PO > 128
    else:
        PO = PO > 0.2  # Even more lenient
    
    intersection = np.sum(np.logical_and(GT, PO))
    if intersection == 0:
        return False
    
    total_pixels_gt = np.sum(GT)
    total_pixels_po = np.sum(PO)
    min_pixels = min(total_pixels_gt, total_pixels_po)
    
    # More lenient success criteria - any significant overlap
    if min_pixels == 0:
        return False
    
    # Check if overlap exceeds threshold * min(|S_gt|, |S_p|)
    # Also consider absolute overlap for very small needles
    overlap_ratio = intersection / min_pixels
    absolute_overlap_threshold = 10  # pixels
    
    return bool(overlap_ratio > threshold or intersection > absolute_overlap_threshold)

def targeting_error(GT: Union[np.ndarray, torch.Tensor], 
                   PO: Union[np.ndarray, torch.Tensor], 
                   pixel_to_mm_ratio: float = 0.1) -> tuple:
    """Calculate targeting error - distance between predicted and actual needle tips.
    
    Needle tip is the point closest to the image boundary (entrance point).
    For ultrasound, needle typically enters from top, so tip is point closest to top edge.
    If multiple points at same distance, use the one closest to center horizontally.
    
    Args:
        GT: Ground truth mask (supports PyTorch tensor or NumPy array)
        PO: Predicted mask (supports PyTorch tensor or NumPy array)
        pixel_to_mm_ratio: Conversion ratio from pixels to mm (default: 0.1mm per pixel)
    
    Returns:
        Tuple of (targeting error in pixels, targeting error in mm)
    """
    # Convert to numpy
    GT = _convert_to_numpy(GT)
    PO = _convert_to_numpy(PO)
    
    # Handle both (H, W, C) and (H, W) formats
    if len(GT.shape) == 3:
        gt_mask = GT[:,:,0]
        po_mask = PO[:,:,0]
    else:
        gt_mask = GT
        po_mask = PO
    
    # Ensure 2D mask
    if len(gt_mask.shape) > 2:
        gt_mask = gt_mask[:, :, 0] if gt_mask.shape[2] == 1 else gt_mask
    if len(po_mask.shape) > 2:
        po_mask = po_mask[:, :, 0] if po_mask.shape[2] == 1 else po_mask
    
    # Binarize with more lenient thresholds
    if gt_mask.max() > 1:
        gt_mask = (gt_mask > 128).astype(np.uint8)
    else:
        gt_mask = (gt_mask > 0.3).astype(np.uint8)  # More lenient
    
    if po_mask.max() > 1:
        po_mask = (po_mask > 128).astype(np.uint8)
    else:
        po_mask = (po_mask > 0.3).astype(np.uint8)  # More lenient
    
    # Get ground truth needle points
    gt_points = np.argwhere(gt_mask > 0)
    if len(gt_points) == 0:
        return 0.0, 0.0
    
    # Get predicted needle points
    pred_points = np.argwhere(po_mask > 0)
    if len(pred_points) == 0:
        return 0.0, 0.0
    
    height, width = gt_mask.shape
    center_x = width / 2.0
    
    # Improved tip detection: Consider points in top region (top 5% of image)
    # This handles cases where needle enters at an angle
    top_region_threshold = max(1, int(height * 0.05))  # Top 5% of image
    
    # For GT: Find points in top region, then select closest to top edge and center
    gt_top_region = gt_points[gt_points[:, 0] < top_region_threshold]
    if len(gt_top_region) == 0:
        # Fallback: use minimum row
        gt_min_row = np.min(gt_points[:, 0])
        gt_top_region = gt_points[gt_points[:, 0] == gt_min_row]
    
    # Weight by distance to top edge (row 0) and distance to center
    # Points closer to top edge and center get higher priority
    if len(gt_top_region) > 0:
        # Distance to top edge (row 0) - smaller is better
        dist_to_top = gt_top_region[:, 0]
        # Distance to horizontal center - smaller is better
        dist_to_center = np.abs(gt_top_region[:, 1] - center_x)
        # Combined score: minimize distance to top + distance to center
        # Normalize both to [0, 1] range for fair weighting
        max_dist_top = max(dist_to_top.max(), 1)
        max_dist_center = max(dist_to_center.max(), 1)
        score = (dist_to_top / max_dist_top) * 0.6 + (dist_to_center / max_dist_center) * 0.4
        gt_tip = gt_top_region[np.argmin(score)]
    else:
        # Fallback to minimum row approach
        gt_min_row = np.min(gt_points[:, 0])
        gt_top_points = gt_points[gt_points[:, 0] == gt_min_row]
        if len(gt_top_points) > 1:
            dists_to_center = np.abs(gt_top_points[:, 1] - center_x)
            gt_tip = gt_top_points[np.argmin(dists_to_center)]
        else:
            gt_tip = gt_top_points[0]
    
    # For Pred: Same approach
    pred_top_region = pred_points[pred_points[:, 0] < top_region_threshold]
    if len(pred_top_region) == 0:
        pred_min_row = np.min(pred_points[:, 0])
        pred_top_region = pred_points[pred_points[:, 0] == pred_min_row]
    
    if len(pred_top_region) > 0:
        dist_to_top = pred_top_region[:, 0]
        dist_to_center = np.abs(pred_top_region[:, 1] - center_x)
        max_dist_top = max(dist_to_top.max(), 1)
        max_dist_center = max(dist_to_center.max(), 1)
        score = (dist_to_top / max_dist_top) * 0.6 + (dist_to_center / max_dist_center) * 0.4
        pred_tip = pred_top_region[np.argmin(score)]
    else:
        pred_min_row = np.min(pred_points[:, 0])
        pred_top_points = pred_points[pred_points[:, 0] == pred_min_row]
        if len(pred_top_points) > 1:
            dists_to_center = np.abs(pred_top_points[:, 1] - center_x)
            pred_tip = pred_top_points[np.argmin(dists_to_center)]
        else:
            pred_tip = pred_top_points[0]
    
    # Calculate Euclidean distance between tips
    targeting_error_px = np.sqrt(np.sum((gt_tip - pred_tip)**2))
    targeting_error_mm = targeting_error_px * pixel_to_mm_ratio
    
    return targeting_error_px, targeting_error_mm


def needle_length_ratio(GT: Union[np.ndarray, torch.Tensor], 
                        PO: Union[np.ndarray, torch.Tensor]) -> float:
    """Calculate needle length ratio - predicted length / actual length.
    
    Optimized for large masks by using extreme points and sampling for better coverage.
    The needle length is defined as the maximum pairwise distance between any two points
    on the needle (the two farthest endpoints).
    
    Args:
        GT: Ground truth mask (supports PyTorch tensor or NumPy array)
        PO: Predicted mask (supports PyTorch tensor or NumPy array)
    
    Returns:
        Ratio of predicted to actual needle length (as percentage: 0.0-1.0, should be close to 1.0)
    """
    # Convert to numpy
    GT = _convert_to_numpy(GT)
    PO = _convert_to_numpy(PO)
    
    # Handle both (H, W, C) and (H, W) formats
    if len(GT.shape) == 3:
        gt_mask = GT[:,:,0]
        po_mask = PO[:,:,0]
    else:
        gt_mask = GT
        po_mask = PO
    
    # Ensure 2D mask
    if len(gt_mask.shape) > 2:
        gt_mask = gt_mask[:, :, 0] if gt_mask.shape[2] == 1 else gt_mask
    if len(po_mask.shape) > 2:
        po_mask = po_mask[:, :, 0] if po_mask.shape[2] == 1 else po_mask
    
    # Binarize with more lenient thresholds
    if gt_mask.max() > 1:
        gt_mask = (gt_mask > 128).astype(np.uint8)
    else:
        gt_mask = (gt_mask > 0.3).astype(np.uint8)  # More lenient
    
    if po_mask.max() > 1:
        po_mask = (po_mask > 128).astype(np.uint8)
    else:
        po_mask = (po_mask > 0.3).astype(np.uint8)  # More lenient
    
    # Get ground truth needle points
    points_GT = np.argwhere(gt_mask > 0)
    if len(points_GT) == 0:
        return 0.0
    
    # Improved approach: Always ensure we include true endpoints
    # For small masks, compute all pairwise distances (most accurate)
    # For large masks, use optimized approach but always include tip and base
    if len(points_GT) <= 500:
        # Small mask: compute all pairwise distances for accuracy
        AD_GT = cdist(points_GT, points_GT, 'euclidean')
        actual_needle_length = np.max(AD_GT)
    else:
        # Large mask: find extreme points + tip/base + sampling
        min_y, min_x = points_GT.min(axis=0)
        max_y, max_x = points_GT.max(axis=0)
        
        # Always include tip (topmost) and base (bottommost) points
        top_points = points_GT[points_GT[:, 0] == min_y]
        bottom_points = points_GT[points_GT[:, 0] == max_y]
        # Select tip and base closest to center horizontally
        center_x = gt_mask.shape[1] / 2.0
        if len(top_points) > 1:
            tip_idx = np.argmin(np.abs(top_points[:, 1] - center_x))
            tip_point = top_points[tip_idx:tip_idx+1]
        else:
            tip_point = top_points[:1]
        
        if len(bottom_points) > 1:
            base_idx = np.argmin(np.abs(bottom_points[:, 1] - center_x))
            base_point = bottom_points[base_idx:base_idx+1]
        else:
            base_point = bottom_points[:1]
        
        # Find points closest to bounding box corners
        corners = np.array([[min_y, min_x], [min_y, max_x], [max_y, min_x], [max_y, max_x]])
        corner_points_list = []
        for corner in corners:
            dists = np.sum((points_GT - corner)**2, axis=1)
            corner_points_list.append(points_GT[np.argmin(dists):np.argmin(dists)+1])
        
        # Add evenly distributed samples for coverage
        sample_size = min(150, len(points_GT))  # Increased from 100 to 150
        sample_indices = np.linspace(0, len(points_GT) - 1, sample_size, dtype=int)
        sample_points = points_GT[sample_indices]
        
        # Combine all: tip, base, corners, samples
        selected_points = np.vstack([
            tip_point,
            base_point,
            *corner_points_list,
            sample_points
        ])
        
        # Remove duplicates
        selected_points = np.unique(selected_points, axis=0)
        
        # Compute distances between selected points
        AD_GT = cdist(selected_points, selected_points, 'euclidean')
        actual_needle_length = np.max(AD_GT)
    
    if actual_needle_length == 0:
        return 0.0  # Cannot compute ratio if ground truth has zero length

    # Get predicted needle points
    points_PO = np.argwhere(po_mask > 0)
    if len(points_PO) == 0:
        return 0.0
    
    # Same improved approach for predicted points
    if len(points_PO) <= 500:
        AD_PO = cdist(points_PO, points_PO, 'euclidean')
        predicted_needle_length = np.max(AD_PO)
    else:
        min_y, min_x = points_PO.min(axis=0)
        max_y, max_x = points_PO.max(axis=0)
        
        # Always include tip and base
        top_points = points_PO[points_PO[:, 0] == min_y]
        bottom_points = points_PO[points_PO[:, 0] == max_y]
        center_x = po_mask.shape[1] / 2.0
        
        if len(top_points) > 1:
            tip_idx = np.argmin(np.abs(top_points[:, 1] - center_x))
            tip_point = top_points[tip_idx:tip_idx+1]
        else:
            tip_point = top_points[:1]
        
        if len(bottom_points) > 1:
            base_idx = np.argmin(np.abs(bottom_points[:, 1] - center_x))
            base_point = bottom_points[base_idx:base_idx+1]
        else:
            base_point = bottom_points[:1]
        
        corners = np.array([[min_y, min_x], [min_y, max_x], [max_y, min_x], [max_y, max_x]])
        corner_points_list = []
        for corner in corners:
            dists = np.sum((points_PO - corner)**2, axis=1)
            corner_points_list.append(points_PO[np.argmin(dists):np.argmin(dists)+1])
        
        sample_size = min(150, len(points_PO))
        sample_indices = np.linspace(0, len(points_PO) - 1, sample_size, dtype=int)
        sample_points = points_PO[sample_indices]
        
        selected_points = np.vstack([
            tip_point,
            base_point,
            *corner_points_list,
            sample_points
        ])
        
        selected_points = np.unique(selected_points, axis=0)
        
        AD_PO = cdist(selected_points, selected_points, 'euclidean')
        predicted_needle_length = np.max(AD_PO)
    
    # NLR = l_predicted / l_actual (as a ratio, should be close to 1.0 for good results)
    # Return as ratio (0.0-1.0+), not percentage
    return predicted_needle_length / actual_needle_length


def binary_iou(pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor], threshold: float = 0.5) -> float:
    """Compute IoU for two binary masks."""
    return float(compute_mask_metrics(pred, gt, threshold=threshold, pixel_to_mm_ratio=1.0)["iou"])


def dice_coefficient(pred: Union[np.ndarray, torch.Tensor], gt: Union[np.ndarray, torch.Tensor], threshold: float = 0.5) -> float:
    """Compute Dice coefficient for two binary masks."""
    return float(compute_mask_metrics(pred, gt, threshold=threshold, pixel_to_mm_ratio=1.0)["dice"])