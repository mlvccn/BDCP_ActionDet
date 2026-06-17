import pickle
import numpy as np
import argparse
import math
import copy
import os
from collections import defaultdict
from scipy.optimize import linear_sum_assignment


# Usage: python compute_video_map.py videoAP JHMDB-GT.pkl your_output.pkl
def area2d_voc(b):
    """Compute the areas for a set of 2D boxes"""
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

def overlap2d_voc(b1, b2):
    """Compute the overlaps between a set of boxes b1 and one box b2"""
    xmin = np.maximum(b1[:, 0], b2[:, 0])
    ymin = np.maximum(b1[:, 1], b2[:, 1])
    xmax = np.minimum(b1[:, 2], b2[:, 2])
    ymax = np.minimum(b1[:, 3], b2[:, 3])

    width = np.maximum(0, xmax - xmin)
    height = np.maximum(0, ymax - ymin)

    return width * height

def iou2d_voc(b1, b2):
    """Compute the IoU between a set of boxes b1 and 1 box b2"""
    if b1.ndim == 1:
        b1 = b1[None, :]
    if b2.ndim == 1:
        b2 = b2[None, :]

    assert b2.shape[0] == 1

    ov = overlap2d_voc(b1, b2)
    union = area2d_voc(b1) + area2d_voc(b2) - ov
    union = np.maximum(union, 1e-12)
    return ov / union


def reconnect_tubes(tube_list, anno_rate, max_gap=2, min_link_iou=0.5):
    def densify_tube_boxes(boxes):
        if len(boxes) <= 1:
            return boxes
        dense = [boxes[0]]
        for prev_box, next_box in zip(boxes[:-1], boxes[1:]):
            prev_frame = int(prev_box[0])
            next_frame = int(next_box[0])
            frame_gap = next_frame - prev_frame
            if frame_gap > 1:
                for step in range(1, frame_gap):
                    alpha = step / float(frame_gap)
                    interp = prev_box.copy()
                    interp[0] = prev_frame + step
                    interp[1:] = prev_box[1:] + alpha * (next_box[1:] - prev_box[1:])
                    dense.append(interp)
            dense.append(next_box)
        return np.stack(dense, axis=0).astype(np.float32)

    grouped = defaultdict(list)
    for tube in tube_list:
        grouped[tube[0]].append((tube[0], float(tube[1]), np.array(tube[2], dtype=np.float32)))

    merged_tubes = []
    for video_name, tubes in grouped.items():
        tubes = sorted(tubes, key=lambda item: int(item[2][0][0]))
        while True:
            prev_indices = []
            next_indices = []
            score_rows = []
            for i, prev_tube in enumerate(tubes):
                prev_boxes = prev_tube[2]
                prev_end = int(prev_boxes[-1][0])
                row_scores = []
                row_next = []
                for j, next_tube in enumerate(tubes):
                    if i == j:
                        continue
                    next_boxes = next_tube[2]
                    if not np.isfinite(prev_boxes[-1][1:5]).all() or not np.isfinite(next_boxes[0][1:5]).all():
                        continue
                    next_start = int(next_boxes[0][0])
                    delta = next_start - prev_end
                    if delta <= anno_rate:
                        continue
                    if delta > (max_gap + 1) * anno_rate:
                        continue
                    if delta % anno_rate != 0:
                        continue
                    missed_steps = delta // anno_rate - 1
                    if missed_steps < 1 or missed_steps > max_gap:
                        continue
                    link_iou = float(iou2d_voc(prev_boxes[-1][1:5], next_boxes[0][1:5])[0])
                    if not np.isfinite(link_iou):
                        continue
                    if link_iou < min_link_iou:
                        continue
                    row_next.append(j)
                    row_scores.append(link_iou)
                if row_next:
                    prev_indices.append(i)
                    next_indices.append(row_next)
                    score_rows.append(row_scores)

            if not score_rows:
                break

            all_next = sorted({idx for row in next_indices for idx in row})
            next_col_map = {idx: col for col, idx in enumerate(all_next)}
            score_matrix = np.full((len(score_rows), len(all_next)), -1e6, dtype=np.float32)
            for row_idx, row_next in enumerate(next_indices):
                for local_idx, tube_idx in enumerate(row_next):
                    score_matrix[row_idx, next_col_map[tube_idx]] = score_rows[row_idx][local_idx]

            if not np.isfinite(score_matrix).all():
                score_matrix = np.nan_to_num(score_matrix, nan=-1e6, posinf=-1e6, neginf=-1e6)

            row_ind, col_ind = linear_sum_assignment(-score_matrix)
            matched_pairs = []
            used_tubes = set()
            for row_idx, col_idx in zip(row_ind.tolist(), col_ind.tolist()):
                if score_matrix[row_idx, col_idx] < min_link_iou:
                    continue
                prev_idx = prev_indices[row_idx]
                next_idx = all_next[col_idx]
                if prev_idx == next_idx or prev_idx in used_tubes or next_idx in used_tubes:
                    continue
                prev_tube = tubes[prev_idx]
                next_tube = tubes[next_idx]
                merged_score = (float(prev_tube[1]) * len(prev_tube[2]) + float(next_tube[1]) * len(next_tube[2])) / (
                    len(prev_tube[2]) + len(next_tube[2])
                )
                merged_boxes = np.concatenate([prev_tube[2], next_tube[2]], axis=0)
                order = np.argsort(merged_boxes[:, 0])
                merged_boxes = merged_boxes[order]
                merged_boxes = densify_tube_boxes(merged_boxes)
                matched_pairs.append((prev_idx, next_idx, (video_name, merged_score, merged_boxes)))
                used_tubes.add(prev_idx)
                used_tubes.add(next_idx)

            if not matched_pairs:
                break

            keep_tubes = []
            replaced = set()
            for prev_idx, next_idx, merged_tube in matched_pairs:
                replaced.add(prev_idx)
                replaced.add(next_idx)
                keep_tubes.append(merged_tube)
            for idx, tube in enumerate(tubes):
                if idx not in replaced:
                    keep_tubes.append(tube)
            tubes = sorted(keep_tubes, key=lambda item: int(item[2][0][0]))

        merged_tubes.extend(tubes)

    return merged_tubes

def iou3d_voc(b1, b2):
    """Compute the IoU between two tubes with same temporal extent"""
    assert b1.shape[0] == b2.shape[0]
    assert np.all(b1[:, 0] == b2[:, 0])

    ov = overlap2d_voc(b1[:, 1:5], b2[:, 1:5])

    return np.mean(ov / (area2d_voc(b1[:, 1:5]) + area2d_voc(b2[:, 1:5]) - ov))


def interpolate_boxes(tube):
    """ tube: [fid, x1, y1, x2, y2]
    """
    new_tube = []
    for box_a, box_b in zip(tube[:-1], tube[1:]):
        tmin, tmax = int(box_a[0]), int(box_b[0])
        new_boxes = [box_a + i / float(tmax - tmin) * (box_b - box_a) for i in range(1, tmax - tmin)]
        new_tube.extend([box_a] + new_boxes)
    new_tube.extend([tube[-1]])
    return np.stack(new_tube, axis=0)


def iou3dt_voc(b1, b2, anno_rate=1, spatialonly=False, temporalonly=False):
    """Compute the spatio-temporal IoU between two tubes"""
    if anno_rate > 1:
        # interpolate b2v(prediction) into temporally consecutive boxes
        b2 = interpolate_boxes(b2)

    tmin = max(b1[0, 0], b2[0, 0])
    tmax = min(b1[-1, 0], b2[-1, 0])

    if tmax < tmin:
        return 0.0

    temporal_inter = tmax - tmin
    temporal_union = max(b1[-1, 0], b2[-1, 0]) - min(b1[0, 0], b2[0, 0])

    tube1 = b1[int(np.where(b1[:, 0] == tmin)[0]): int(np.where(b1[:, 0] == tmax)[0]) + 1, :]
    tube2 = b2[int(np.where(b2[:, 0] == tmin)[0]): int(np.where(b2[:, 0] == tmax)[0]) + 1, :]

    if temporalonly:
        return temporal_inter / temporal_union
    return iou3d_voc(tube1, tube2) * (1. if spatialonly else temporal_inter / temporal_union)

def pr_to_ap_voc(pr):
    precision = pr[:,0]
    recall = pr[:,1]
    recall = np.concatenate([[0], recall, [1]])
    precision = np.concatenate([[0], precision, [0]])

    # Preprocess precision to be a non-decreasing array
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = np.maximum(precision[i], precision[i + 1])

    indices = np.where(recall[1:] != recall[:-1])[0] + 1
    average_precision = np.sum(
        (recall[indices] - recall[indices - 1]) * precision[indices])
    return average_precision


def load_input(data_in):
    if isinstance(data_in, str):
        if os.path.isfile(data_in) and data_in.endswith(".pkl"):
            data_out = pickle.load(open(data_in,'rb'),encoding='latin1')
    elif isinstance(data_in, dict):
        data_out = copy.deepcopy(data_in)
    else:
        raise ValueError("Invalid input format (should be pickle file or dictionary!)")
    return data_out


def frameAP(groundtruth, detections, thr, start_cls=0, print_info=True):

    GT = load_input(groundtruth)
    alldets = load_input(detections)
    vlist = GT['videos']

    results = {}
    for ilabel, label in enumerate(GT['labels']):
        dets = alldets[ilabel + start_cls]
        # detections = alldets[alldets[:, 2] == ilabel, :]

        # load ground-truth of this class
        gt = {}
        for iv, v in enumerate(vlist):
            tubes = GT['gttubes'][v]

            if ilabel + start_cls not in tubes:
                continue

            for tube in tubes[ilabel]:
                for i in range(tube.shape[0]):
                    k = (iv, int(tube[i, 0]))
                    if k not in gt:
                        gt[k] = []
                    gt[k].append(tube[i, 1:5].tolist())

        for k in gt:
            gt[k] = np.array(gt[k])

        # pr will be an array containing precision-recall values
        pr = np.empty((len(dets), 2), dtype=np.float64)  # precision,recall
        gt_num = sum([g.shape[0] for g in gt.values()])
        if gt_num==0:
            if print_info:
                print('no such label',ilabel,label)
            continue
        fp = 0  # false positives
        tp = 0  # true positives

        is_gt_box_detected={}
        for i, j in enumerate(np.argsort(-dets[:, 3])):
            k = (int(dets[j, 0]), int(dets[j, 1]))
            box = dets[j, 4:8]
            ispositive = False
            
            if k in gt:
                if k not in is_gt_box_detected:
                    is_gt_box_detected[k] = np.zeros(gt[k].shape[0], dtype=bool)
                ious = iou2d_voc(gt[k], box)
                amax = np.argmax(ious)

                if ious[amax] >= thr:
                    if not is_gt_box_detected[k][amax]:
                        ispositive = True
                        is_gt_box_detected[k][amax]=True

            if ispositive:
                tp += 1
            else:
                fp += 1

            pr[i, 0] = float(tp) / float(tp + fp)
            pr[i, 1] = float(tp) / float(gt_num)

        results[label] = pr

    # display results
    ap = 100 * np.array([pr_to_ap_voc(results[label]) for label in results])
    class_result={}
    for label in results:
        class_result[label]=pr_to_ap_voc(results[label])*100
    frameap_result = np.mean(ap)
    if print_info:
        print('frameAP_{}\n'.format(thr))
        for l in class_result:
            print("{:20s} {:8.2f}".format(l,class_result[l]))
        print("{:20s} {:8.2f}".format("mAP", frameap_result))
    return frameap_result


# def videoAP(groundtruth, detections, thr, start_cls=0, anno_rate=1, print_info=True, spatial_only=False, temporal_only=False):

#     GT = load_input(groundtruth)
#     alldets = load_input(detections)
#     vlist = GT['videos']

#     res = {}
#     for ilabel in range(len(GT['labels'])):
#         detections = alldets[ilabel + start_cls]
#         # load ground-truth
#         gt = {}
#         for v in vlist:
#             tubes = GT['gttubes'][v]

#             if ilabel + start_cls not in tubes:
#                 continue

#             gt[v] = tubes[ilabel]

#             if len(gt[v]) == 0:
#                 del gt[v]

#         # precision,recall
#         pr = np.empty((len(detections), 2), dtype=np.float64)

#         gt_num = sum([len(g) for g in gt.values()])  # false negatives
#         fp = 0  # false positives
#         tp = 0  # true positives
#         if gt_num==0:
#             if print_info:
#                 print('no such label', ilabel, GT['labels'][ilabel])
#             continue
#         is_gt_box_detected={}
#         for i, j in enumerate(np.argsort(-np.array([dd[1] for dd in detections]))):
#             v, score, tube = detections[j]
#             ispositive = False
#             if v in gt:
#                 if v not in is_gt_box_detected:
#                     is_gt_box_detected[v] = np.zeros(len(gt[v]), dtype=bool)
#                 ious = [iou3dt_voc(g, tube, anno_rate=anno_rate, spatialonly=spatial_only, temporalonly=temporal_only) for g in gt[v]]
#                 amax = np.argmax(ious)
#                 if ious[amax] >= thr:
#                     if not is_gt_box_detected[v][amax]:
#                         ispositive = True
#                         is_gt_box_detected[v][amax] = True

#             if ispositive:
#                 tp += 1
#             else:
#                 fp += 1

#             pr[i, 0] = float(tp) / float(tp + fp)
#             pr[i, 1] = float(tp) / float(gt_num)
#         res[GT['labels'][ilabel]] = pr

#     # display results
#     ap = 100 * np.array([pr_to_ap_voc(res[label]) for label in res])
#     videoap_result = np.mean(ap)
#     class_result={}
#     for label in res:
#         class_result[label] = pr_to_ap_voc(res[label])*100

#     if print_info:
#         print('VideoAP_{}\n'.format(thr) + '-'*25)
#         for l in class_result:
#             print("{:20s} {:8.2f}".format(l,class_result[l]))
#         print("{:20s} {:8.2f}".format("mAP", videoap_result))
    
#     # wrap the results
#     eval_res = {'PascalBoxes_PerformanceByCategory/AP@{}IOU/{}'.format(thr, label): ap 
#                 for label, ap in class_result.items()}
#     eval_res.update({'PascalBoxes_Precision/mAP@{}IOU'.format(thr): videoap_result})
#     return eval_res

def videoAP(groundtruth, detections, thr, start_cls=0, anno_rate=1, print_info=True,
            spatial_only=False, temporal_only=False):
    """
    Evaluate video AP for one or multiple IoU thresholds.
    
    Args:
        thr: float or list of floats (e.g., 0.5 or [0.5, 0.2])
    """
    from copy import deepcopy

    # Normalize thr to list
    if not isinstance(thr, (list, tuple)):
        thr_list = [thr]
    else:
        thr_list = list(thr)

    GT = load_input(groundtruth)
    alldets = load_input(detections)
    vlist = GT['videos']
    labels = GT['labels']

    # Precompute per-class detection and GT
    all_res_by_iou = {t: {} for t in thr_list}  # {iou: {label: pr_curve}}

    for ilabel in range(len(labels)):
        class_detections = alldets[ilabel + start_cls]
        label_name = labels[ilabel]

        # Load ground truth tubes for this class
        gt = {}
        for v in vlist:
            tubes = GT['gttubes'][v]
            if ilabel + start_cls not in tubes:
                continue
            gt[v] = tubes[ilabel]
            if len(gt[v]) == 0:
                del gt[v]

        gt_num = sum([len(g) for g in gt.values()])
        if gt_num == 0:
            if print_info:
                print('No GT for label:', ilabel, label_name)
            # Still need to initialize empty PR for all IoUs
            for t in thr_list:
                all_res_by_iou[t][label_name] = np.empty((0, 2))
            continue

        # Sort detections by score
        if len(class_detections) == 0:
            scores = []
            sorted_indices = []
        else:
            scores = [dd[1] for dd in class_detections]
            sorted_indices = np.argsort(-np.array(scores))

        # For each IoU threshold, compute TP/FP independently
        for t in thr_list:
            fp = 0
            tp = 0
            is_gt_box_detected = {}

            pr_list = []  # list of (precision, recall)

            for idx_in_sorted in sorted_indices:
                v, score, tube = class_detections[idx_in_sorted]
                ispositive = False

                if v in gt:
                    if v not in is_gt_box_detected:
                        is_gt_box_detected[v] = np.zeros(len(gt[v]), dtype=bool)
                    ious = [
                        iou3dt_voc(g, tube, anno_rate=anno_rate,
                                    spatialonly=spatial_only,
                                    temporalonly=temporal_only)
                        for g in gt[v]
                    ]
                    amax = np.argmax(ious)
                    if ious[amax] >= t and not is_gt_box_detected[v][amax]:
                        ispositive = True
                        is_gt_box_detected[v][amax] = True

                if ispositive:
                    tp += 1
                else:
                    fp += 1

                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / gt_num
                pr_list.append([precision, recall])

            if pr_list:
                pr_array = np.array(pr_list, dtype=np.float64)
            else:
                pr_array = np.empty((0, 2))

            all_res_by_iou[t][label_name] = pr_array

    # Compute AP for each IoU and each class
    eval_res = {}
    for t in thr_list:
        class_aps = {}
        for label in labels:
            pr_curve = all_res_by_iou[t][label]
            if pr_curve.size == 0:
                ap_val = 0.0
            else:
                ap_val = pr_to_ap_voc(pr_curve) * 100.0  # convert to percentage
            class_aps[label] = ap_val
            eval_res[f'PascalBoxes_PerformanceByCategory/AP@{t}IOU/{label}'] = ap_val

        mAP = np.mean(list(class_aps.values()))
        eval_res[f'PascalBoxes_Precision/mAP@{t}IOU'] = mAP

        if print_info:
            print(f'\nVideoAP @{t}\n' + '-' * 25)
            for label in labels:
                print(f"{label:20s} {class_aps[label]:8.2f}")
            print(f"{'mAP':20s} {mAP:8.2f}")

    return eval_res

def videoAP_all(groundtruth, detections, print_info=True):
    high_ap = 0
    for i in range(10):
        thr = 0.5 + 0.05 * i
        high_ap += videoAP(groundtruth, detections, thr, print_info=False)
    high_ap = high_ap / 10.0
    
    low_ap=0
    for i in range(9):
        thr = 0.05 + 0.05 * i
        low_ap += videoAP(groundtruth, detections, thr, print_info=False)
    low_ap = low_ap / 9.0

    all_ap=0
    for i in range(9):
        thr = 0.1+0.1*i
        all_ap += videoAP(groundtruth, detections, thr, print_info=False)
    all_ap= all_ap/9.0

    if print_info:
        print('\nVideoAP_0.05:0.45: {:8.2f} \n'.format(low_ap))
        print('VideoAP_0.10:0.90: {:8.2f} \n'.format(all_ap))
        print('VideoAP_0.50:0.95: {:8.2f} \n'.format(high_ap))


def videoAP_error(groundtruth, detections, thr, print_info=False):

    GT = load_input(groundtruth)
    alldets = load_input(detections)
    vlist = GT['test_videos'][0]
    
    th_s = math.sqrt(thr)
    th_t = math.sqrt(thr)

    res = {}
    dupgt={}
    for v in vlist:
        dupgt[v]=GT['gttubes'][v]
    ## compute video error for every class
    for ilabel in range(len(GT['labels'])):
        detections = alldets[ilabel]

        pr = np.zeros((len(detections), 11), dtype=np.float32)

        gt_num=0
        for v in dupgt:
            if ilabel in dupgt[v]:
                gt_num=gt_num+len(dupgt[v][ilabel])
        fp = 0  # false positives
        tp = 0  # true positives
        ER = 0  # repeat error repeat predict for the same instance
        EN = 0  # extra error
        EL = 0  # localization errors
        EC = 0  # classification error
        ET = 0  # timing error
        ECT = 0 # cls + time
        ECL = 0 # cls + loc
        ETL = 0 # time + loc
        ECTL = 0 # cls + time + loc
        
        is_gt_box_detected={}
        for i, j in enumerate(np.argsort(-np.array([dd[1] for dd in detections]))):
            v, score, tube = detections[j]
            ispositive = False
            end = False
            if ilabel in dupgt[v]:
                if v not in is_gt_box_detected:
                    is_gt_box_detected[v] = np.zeros(len(dupgt[v][ilabel]), dtype=bool)
                ious = [iou3dt_voc(g, tube) for g in dupgt[v][ilabel]]
                amax = np.argmax(ious)
                if ious[amax] >= thr:
                    if not is_gt_box_detected[v][amax]:
                        ispositive=True
                        is_gt_box_detected[v][amax]=True
                    else:
                        ER += 1
                    end=True
            if end==False:
                ious=[]
                for ll in dupgt[v]:
                    if ll==ilabel:
                        continue
                    for g in dupgt[v][ll]:
                        ious.append(iou3dt_voc(g, tube))
                if ious!=[]:
                    amax = np.argmax(ious)
                    if ious[amax] >= thr:
                        EC += 1
                        end=True
            if end == False:
                all_gt=[]
                ious=[]
                for ll in dupgt[v]:
                    for g in dupgt[v][ll]:
                        all_gt.append((ll,g))
                        ious.append(iou3dt_voc(g, tube))
                amax = np.argmax(ious)
                assert(ious[amax]<thr)
                if ious[amax]>0:
                    t_iou=iou3dt_voc(all_gt[amax][1], tube, temporalonly=True)
                    s_iou=iou3dt_voc(all_gt[amax][1], tube, spatialonly=True)
                    if all_gt[amax][0]==ilabel:
                        assert(t_iou<th_t or s_iou<th_s)
                        if t_iou >= th_t:
                            EL+=1
                            end=True
                        elif s_iou >= th_s:
                            ET+=1
                            end=True
                        else:
                            ETL+=1
                            end=True
                    else:
                        assert(t_iou<th_t or s_iou<th_s)
                        if t_iou >= th_t:
                            ECL+=1
                            end=True
                        elif s_iou >= th_s:
                            ECT+=1
                            end=True
                        else:
                            ECTL+=1
                            end=True
                else:
                    EN += 1
                    end = True
            assert(end == True) 
            if ispositive:
                tp += 1
                # fn -= 1
            else:
                fp += 1
            assert(fp==(ER+EN+EL+EC+ET+ECT+ECL+ETL+ECTL))
            pr[i, 0] = max(float(tp) / float(tp + fp), 0.)
            pr[i, 1] = max(float(tp) / float(gt_num), 0.)
            pr[i, 2] = max(float(ER) / float(tp + fp), 0.)
            pr[i, 3] = max(float(EN) / float(tp + fp), 0.)
            pr[i, 4] = max(float(EL) / float(tp + fp), 0.)
            pr[i, 5] = max(float(EC) / float(tp + fp), 0.)
            pr[i, 6] = max(float(ET) / float(tp + fp), 0.)
            pr[i, 7] = max(float(ECT) / float(tp + fp), 0.)
            pr[i, 8] = max(float(ECL) / float(tp + fp), 0.)
            pr[i, 9] = max(float(ETL) / float(tp + fp), 0.)
            pr[i, 10] = max(float(ECTL) / float(tp + fp), 0.)
            
        res[GT['labels'][ilabel]] = pr

    # display results
    AP = 100 * np.array([pr_to_ap_voc(res[label][:, [0, 1]]) for label in res])
    othersap = [100 * np.array([pr_to_ap_voc(res[label][:, [j, 1]]) for label in res]) for j in range(2, 11)]

    ER = othersap[0]
    EN = othersap[1]
    EL = othersap[2]
    EC = othersap[3]
    ET = othersap[4]
    ECT = othersap[5]
    ECL = othersap[6]
    ETL = othersap[7]
    ECTL = othersap[8]
    #missed detections = 1-recalll
    EM=[]
    for label in res:
        if res[label].shape[0]!=0:
            EM.append(100-100*res[label][-1, 1])
        else:
            EM.append(100)
    EM=np.array(EM)

    LIST = [AP, ER, EN, EL, EC, ET, ECT, ECL, ETL, ECTL, EM]

    if print_info:
        print('Error Analysis')
        print("")
        print("{:20s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s} {:8s}".format('label', '  AP ', '  Repeat ', ' Extra ', ' Loc. ', ' Cls. ', ' Time ', ' Cls.+Time ',' Cls.+Loc. ',' Time+Loc. ',' C+T+L ', ' missed '))
        print("")
        for il, label in enumerate(res):
            print("{:20s} ".format(label) + " ".join(["{:8.2f}".format(L[il]) for L in LIST]))
        print("")
        print("{:20s} ".format("mean") + " ".join(["{:8.2f}".format(np.mean(L)) for L in LIST]))
        print("")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
      "task",
      help="evaluate type.")
    parser.add_argument(
      "groundtruth",
      help="pkl file containing ground truth.")
    parser.add_argument(
      "detections",
      help="pkl file containing detections.")
    parser.add_argument(
      "-t",
      "--thr",
      help="threshold evaluating detections.",
      type=float,
      default=0.5)
    args=parser.parse_args()

    if args.task == 'frameAP':
        frameAP(args.groundtruth, args.detections, args.thr)
    
    elif args.task == 'videoAP':
        videoAP(args.groundtruth, args.detections, args.thr)
    
    elif args.task == 'videoAP_all':
        videoAP_all(args.groundtruth, args.detections)
    
    elif args.task == 'videoAP_error':
        videoAP_error(args.groundtruth, args.detections, args.thr)
    
    else:
        raise NotImplementedError('Not implemented:' + args.task)


def prediction_to_tubes(detections_csv, normalized=False, anno_rate=1):
    """ Refer to https://github.com/joslefaure/HIT/blob/master/evaluation_ucf24_jhmdb/make_video_detection.py
    """
    detections_pkl = defaultdict(list)
    # loop frames
    for image_key, dets in detections_csv.items():
        video_name, frame_id = image_key.split(",")[0], image_key.split(",")[1]
        boxes, scores, action_ids = dets['boxes'], dets['scores'], dets['action_ids']
        assert boxes.shape[0] == scores.shape[0] == action_ids.shape[0]
        # loop boxes
        for box, score, action_id in zip(boxes, scores, action_ids):
            if not normalized:
                x1, y1, x2, y2 = round(box[0]), round(box[1]), round(box[2]), round(box[3])
            else:  # for normalized boxes, we do not apply rounding
                x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            existed = False
            for tube in detections_pkl[action_id]:
                if video_name not in tube:
                    continue
                # tube existed
                tube_boxes = tube[2]
                frame_id_prev = tube_boxes[-1][0]
                if int(frame_id_prev) + anno_rate == int(frame_id): # frame number supposed to be continuous
                    tube_update = list(tube)  # copy the old tube
                    existed = True
                    # averaging the scores of old tube
                    frame_cnt, score_cnt = 0, 0
                    for box in tube_boxes:
                        frame_cnt += 1
                        score_cnt += box[-1]
                    # update frame_cnt and score_cnt
                    frame_cnt += 1
                    score_cnt += score
                    new_score = score_cnt / frame_cnt

                    tube_update[1] = new_score
                    tube_update[2].append([frame_id, x1, y1, x2, y2, score])

                    # update tube
                    detections_pkl[action_id].remove(tube)
                    detections_pkl[action_id].append(tuple(tube_update))
                    break

            if not existed:
                # init the new tube with the first detection
                tube = (video_name, score, [[frame_id, x1, y1, x2, y2, score]])
                detections_pkl[action_id].append(tube)
    
    # change tube_boxes to numpy array
    for k, tube_list in detections_pkl.items():
        new_tube_list = []
        for tube in tube_list:
            x = list(tube)
            x[2] = np.array(x[2], dtype = np.float32)
            new_tube_list.append(tuple(x))
        detections_pkl[k] = reconnect_tubes(new_tube_list, anno_rate=anno_rate, max_gap=2, min_link_iou=0.5)
    
    return detections_pkl


def gt_to_tubes(boxes_gt, labels_gt, excluded_keys, logger, normalized=False, anno_rate=1):
    vid_frames = defaultdict(list)
    for image_key in boxes_gt:
        if image_key in excluded_keys:
            logger.info(("Found excluded timestamp in ground truth: %s. "
                        "It will be ignored."), image_key)
            continue
        vid, fid = image_key.split(",")  # video_id and frame_id
        if vid in vid_frames:
            vid_frames[vid].append(int(fid))
        else:
            vid_frames[vid] = [int(fid)]
    
    gt_tubes = defaultdict(lambda: defaultdict(list))
    for vid, fids in vid_frames.items():
        for fid in sorted(fids):  # sort the frame_list of each video
            img_key = "%s,%04d" % (vid, float(fid))
            for action, box in zip(labels_gt[img_key], boxes_gt[img_key]): 
                # find the matched tube from existing gt_tubes
                matched_tube = None
                for tube in gt_tubes[vid][action]:
                    if tube[-1][0] + anno_rate == fid:  # same video and continuous frame ID
                        matched_tube = tube
                        break
                if not normalized:
                    x1, y1, x2, y2 = round(box[0]), round(box[1]), round(box[2]), round(box[3])
                else:  # for normalized boxes, we do not apply rounding
                    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
                # update the matched tube
                if matched_tube:
                    matched_tube.append([fid, x1, y1, x2, y2])
                else:
                    # create new tube if no matched tube
                    new_tube = [[fid, x1, y1, x2, y2]]
                    gt_tubes[vid][action].append(new_tube)
    
    # Convert lists to numpy arrays
    for vid, action_tubes in gt_tubes.items():
        for action, tubes in action_tubes.items():
            for i in range(len(tubes)):
                tubes[i] = np.array(tubes[i])
    
    return gt_tubes
