"""Dependency-free 3D IoU and AP evaluation for CustomDataset boxes."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def _cross_2d(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _box_corners_xy(box):
    x, y, _, length, width, _, yaw = np.asarray(box, dtype=np.float64)[:7]
    local = np.asarray(
        [
            [length / 2, width / 2],
            [-length / 2, width / 2],
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
        ],
        dtype=np.float64,
    )
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    rotation = np.asarray([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
    return local @ rotation.T + np.asarray([x, y])


def _line_intersection(segment_start, segment_end, clip_start, clip_end):
    segment = segment_end - segment_start
    clip = clip_end - clip_start
    denominator = _cross_2d(segment, clip)
    if abs(denominator) < 1e-12:
        return segment_end
    fraction = _cross_2d(clip_start - segment_start, clip) / denominator
    return segment_start + fraction * segment


def _convex_intersection(subject_polygon, clip_polygon):
    output = [point.copy() for point in subject_polygon]
    for index, clip_start in enumerate(clip_polygon):
        clip_end = clip_polygon[(index + 1) % len(clip_polygon)]
        input_polygon = output
        output = []
        if not input_polygon:
            break

        def inside(point):
            return _cross_2d(clip_end - clip_start, point - clip_start) >= -1e-9

        previous = input_polygon[-1]
        previous_inside = inside(previous)
        for current in input_polygon:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(_line_intersection(previous, current, clip_start, clip_end))
                output.append(current)
            elif previous_inside:
                output.append(_line_intersection(previous, current, clip_start, clip_end))
            previous = current
            previous_inside = current_inside
    return np.asarray(output, dtype=np.float64)


def _polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    return 0.5 * abs(
        np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
        - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
    )


def iou_3d(box_a, box_b):
    """Return the exact yaw-oriented 3D IoU for two [x,y,z,l,w,h,yaw] boxes."""
    box_a = np.asarray(box_a, dtype=np.float64)[:7]
    box_b = np.asarray(box_b, dtype=np.float64)[:7]
    if np.any(box_a[3:6] <= 0) or np.any(box_b[3:6] <= 0):
        return 0.0

    intersection_polygon = _convex_intersection(_box_corners_xy(box_a), _box_corners_xy(box_b))
    intersection_area = _polygon_area(intersection_polygon)
    a_bottom, a_top = box_a[2] - box_a[5] / 2, box_a[2] + box_a[5] / 2
    b_bottom, b_top = box_b[2] - box_b[5] / 2, box_b[2] + box_b[5] / 2
    intersection_height = max(0.0, min(a_top, b_top) - max(a_bottom, b_bottom))
    intersection_volume = intersection_area * intersection_height
    volume_a = float(np.prod(box_a[3:6]))
    volume_b = float(np.prod(box_b[3:6]))
    union = volume_a + volume_b - intersection_volume
    return float(intersection_volume / union) if union > 0 else 0.0


def _interpolated_ap(recall, precision, recall_points):
    values = []
    for recall_threshold in recall_points:
        valid = precision[recall >= recall_threshold]
        values.append(float(valid.max()) if valid.size else 0.0)
    return 100.0 * float(np.mean(values))


def evaluate_3d_map(det_annos, gt_infos, class_names, iou_threshold=0.5):
    """Evaluate global, score-ranked detection AP and return OpenPCDet-style output."""
    gt_by_frame = {}
    for info in gt_infos:
        frame_id = str(info["point_cloud"]["lidar_idx"])
        annos = info["annos"]
        gt_by_frame[frame_id] = {
            "names": np.asarray(annos["name"]),
            "boxes": np.asarray(annos["gt_boxes_lidar"], dtype=np.float64)[:, :7],
        }

    detections = []
    for det_anno in det_annos:
        frame_id = str(det_anno["frame_id"])
        names = np.asarray(det_anno["name"])
        scores = np.asarray(det_anno["score"], dtype=np.float64)
        boxes = np.asarray(det_anno["boxes_lidar"], dtype=np.float64).reshape(-1, 7)
        for name, score, box in zip(names, scores, boxes):
            detections.append((float(score), frame_id, str(name), box))
    detections.sort(key=lambda item: item[0], reverse=True)

    output_lines = []
    result_dict = {}
    class_ap_values = []
    for class_name in class_names:
        matched = {
            frame_id: np.zeros(len(data["boxes"]), dtype=bool)
            for frame_id, data in gt_by_frame.items()
        }
        num_gt = sum(int(np.count_nonzero(data["names"] == class_name)) for data in gt_by_frame.values())
        true_positives = []
        false_positives = []
        ranked_scores = []
        matched_ious = []

        for score, frame_id, detected_name, detected_box in detections:
            if detected_name != class_name:
                continue
            ranked_scores.append(score)
            frame_gt = gt_by_frame.get(frame_id)
            best_index = -1
            best_iou = 0.0
            if frame_gt is not None:
                for gt_index, (gt_name, gt_box) in enumerate(zip(frame_gt["names"], frame_gt["boxes"])):
                    if gt_name != class_name or matched[frame_id][gt_index]:
                        continue
                    overlap = iou_3d(detected_box, gt_box)
                    if overlap > best_iou:
                        best_iou = overlap
                        best_index = gt_index

            is_true_positive = best_index >= 0 and best_iou >= iou_threshold
            if is_true_positive:
                matched[frame_id][best_index] = True
                matched_ious.append(best_iou)
            true_positives.append(1.0 if is_true_positive else 0.0)
            false_positives.append(0.0 if is_true_positive else 1.0)

        true_positives = np.cumsum(np.asarray(true_positives, dtype=np.float64))
        false_positives = np.cumsum(np.asarray(false_positives, dtype=np.float64))
        recall = true_positives / max(num_gt, 1)
        precision = true_positives / np.maximum(true_positives + false_positives, 1e-12)
        if precision.size:
            precision = np.maximum.accumulate(precision[::-1])[::-1]

        ap_r40 = _interpolated_ap(recall, precision, np.arange(1, 41) / 40.0)
        ap_r11 = _interpolated_ap(recall, precision, np.linspace(0.0, 1.0, 11))
        final_tp = int(true_positives[-1]) if true_positives.size else 0
        final_fp = int(false_positives[-1]) if false_positives.size else 0
        final_recall = final_tp / max(num_gt, 1)
        final_precision = final_tp / max(final_tp + final_fp, 1)
        mean_matched_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

        output_lines.extend(
            [
                f"{class_name} 3D AP_R40@IoU={iou_threshold:.2f}: {ap_r40:.4f}",
                f"{class_name} 3D AP_R11@IoU={iou_threshold:.2f}: {ap_r11:.4f}",
                f"GT={num_gt}, predictions={len(ranked_scores)}, TP={final_tp}, FP={final_fp}",
                f"precision={final_precision:.6f}, recall={final_recall:.6f}, "
                f"mean_matched_iou={mean_matched_iou:.6f}",
            ]
        )
        prefix = f"{class_name}_3d_iou_{iou_threshold:.2f}"
        result_dict.update(
            {
                f"{prefix}/AP_R40": ap_r40,
                f"{prefix}/AP_R11": ap_r11,
                f"{prefix}/precision": final_precision,
                f"{prefix}/recall": final_recall,
                f"{prefix}/mean_matched_iou": mean_matched_iou,
                f"{prefix}/num_gt": num_gt,
                f"{prefix}/num_predictions": len(ranked_scores),
                f"{prefix}/tp": final_tp,
                f"{prefix}/fp": final_fp,
            }
        )
        class_ap_values.append(ap_r40)

    mean_ap_r40 = float(np.mean(class_ap_values)) if class_ap_values else 0.0
    result_dict[f"mAP_3d_R40_iou_{iou_threshold:.2f}"] = mean_ap_r40
    output_lines.append(f"mAP 3D AP_R40@IoU={iou_threshold:.2f}: {mean_ap_r40:.4f}")
    return "\n".join(output_lines), result_dict
