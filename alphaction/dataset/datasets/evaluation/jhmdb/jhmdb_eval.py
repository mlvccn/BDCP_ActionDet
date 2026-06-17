import os
from pprint import pformat
from ..pascal_wrapper import frame_mAP_pascal
from ..evaluate_map import frameAP, videoAP, prediction_to_tubes
import numpy as np
import tempfile, csv
from collections import defaultdict
import copy
from ..pascal_evaluation.np_box_ops import iou

import torch
import torch.nn.functional as F
import re


def prepare_for_frame_ap(predictions, dataset, num_classes, score_thresh=0.0):
    _results, _targets = {}, {}
    gt_info = defaultdict(list)
    # get ground truth
    for vid, label, i, frame_id, box in dataset.samples_list:
        image_key = make_image_key(vid, frame_id)
        gt_boxes = np.array(box[None])  # (1, 4), box coordinates in raw resolution
        
        # coordinate normalization
        raw_resolution = dataset.data['resolution'][vid]  # (H, W)
        gt_boxes[:, [0, 2]] /= float(raw_resolution[1])  # Width
        gt_boxes[:, [1, 3]] /= float(raw_resolution[0])  # Height

        # label transformation
        gt_labels = dataset._labels_transform(label, num_classes, 1, onehot=False, training=False)  # (1,), onehot
        gt_labels = [l + 1 for l in gt_labels]  # evaluator accept labels starting from 1
        _targets[image_key] = {
            "bbox": gt_boxes,
            "labels": gt_labels,
            'resolution': raw_resolution
        }
        gt_info[vid].append(int(frame_id))
    gt_info = {vid: sorted(frame_list) for vid, frame_list in gt_info.items()}

    # get detections
    for sample_id, prediction in enumerate(predictions):
        # dict(vid=vid, frame_id=frame_id, box=box, label=label, resolution=raw_resolution)
        info = dataset.get_video_info(sample_id)
        if len(prediction) == 0:
            continue
        
        # get the prediction
        boxes = prediction[0].numpy()  # (N, 4), normalized coordinates w.r.t. input resolution
        scores = torch.sigmoid(prediction[1]) if dataset.multilabel_action else F.softmax(prediction[1], dim=-1)
        scores = scores.numpy()  # (N, K)  # No background class.
        # filtering with score threshold
        box_ids, action_ids = np.where(scores >= score_thresh)
        boxes = boxes[box_ids, :]
        scores = scores[box_ids, action_ids]

        # the only case when this is True, is that open_vocabulary=True & EAL_OPEN=False
        if dataset.open_vocabulary and (not dataset.eval_open):
            action_ids = np.array([dataset.closed_to_open[id] for id in action_ids])

        image_key = make_image_key(info['vid'], info['frame_id'])
        _results[image_key] = {
            "boxes": boxes,
            "scores": scores,
            "action_ids": action_ids + 1
        }
    return _results, _targets, gt_info


def make_image_key(video_id, frame_id):
    """Returns a unique identifier for a video id & frame_id."""
    return "%s,%05d" % (video_id, float(frame_id))


def prepare_for_video_ap(predictions, dataset, score_thresh=0.0):
    # get detections
    _results = {}
    for sample_id, prediction in enumerate(predictions):
        # dict(vid=vid, frame_id=frame_id, box=box, label=label, resolution=raw_resolution)
        info = dataset.get_video_info(sample_id)
        if len(prediction) == 0:
            continue
        
        # get the prediction
        boxes = prediction[0].numpy()  # (N, 4), normalized coordinates w.r.t. input resolution
        # boxes to raw resolution
        boxes[:, [0, 2]] *= info['resolution'][1]  # x1, x2
        boxes[:, [1, 3]] *= info['resolution'][0]  # y1, y2
        # scores
        scores = torch.sigmoid(prediction[1]) if dataset.multilabel_action else F.softmax(prediction[1], dim=-1)
        scores = scores.numpy()  # (N, K) 
        # filtering with score threshold
        box_ids, action_ids = np.where(scores >= score_thresh)
        boxes = boxes[box_ids, :]
        scores = scores[box_ids, action_ids]

        # the only case when this is True, is that open_vocabulary=True & EAL_OPEN=False
        if dataset.open_vocabulary and (not dataset.eval_open):
            action_ids = np.array([dataset.closed_to_open[id] for id in action_ids])

        image_key = make_image_key(info['vid'], info['frame_id'])
        _results[image_key] = {
            "boxes": boxes,
            "scores": scores,
            "action_ids": action_ids
        }
    return _results


def logits_to_scores(logits, multilabel=False):
    """ logits: (B, K)
    """    
    if multilabel:
        return torch.sigmoid(logits) 
    else:
        return F.softmax(logits, dim=-1)


def prepare_preds_ind(predictions, dataset, score_thresh=0.0, cls_offset=0, normalize=False):
    # get detections
    ids_known = list(dataset.open_to_closed.keys())
    ids_unknown = list(dataset.open_to_unseen.keys())
    
    _results_known, _results_unknown = {}, {}
    for sample_id, prediction in enumerate(predictions):
        # dict(vid=vid, frame_id=frame_id, box=box, label=label, resolution=raw_resolution)
        info = dataset.get_video_info(sample_id)
        if len(prediction) == 0:
            continue
        image_key = make_image_key(info['vid'], info['frame_id'])
        
        # get the prediction
        boxes = prediction[0].numpy()  # (N, 4), normalized coordinates w.r.t. input resolution
        scores = prediction[1]

        if dataset.prior_boxes_test:
            ### method 3 #####
            boxes_prior, scores_prior = dataset.dets_data[sample_id]  # (M, 4), (M, Ck+Cu)
            boxes_prior = boxes_prior.numpy()
            iou_mat = iou(boxes, boxes_prior)  # (N, M)
            maxids = np.argmax(iou_mat, axis=1)  # (N,)
            pred_cls = scores.argmax(dim=-1)  # (N,)
            for i, c in enumerate(pred_cls):
                bid = maxids[i]
                pri_c = scores_prior[bid].argmax(dim=-1)
                ## replacing the box and scores if predictions of ours and gdino/maskrcnn are not consistent!
                if (c in ids_known and pri_c in ids_unknown) or \
                   (c in ids_unknown and pri_c in ids_known):
                    boxes[i] = boxes_prior[bid]
                    scores[i] = scores_prior[bid]

        if not normalize:
            # boxes to raw resolution
            boxes[:, [0, 2]] *= info['resolution'][1]  # x1, x2
            boxes[:, [1, 3]] *= info['resolution'][0]  # y1, y2
        
        if info['vid'] in dataset.data_known['videos']:
            scores_known = scores[:, ids_known]  # logits, (N, K) classes defined in open-world K=21
            # logits to scores
            scores_known = logits_to_scores(scores_known, multilabel=dataset.multilabel_action)
            scores_known = scores_known.numpy()  # (N, K) 
            
            # filtering with score threshold (known)
            box_ids, action_ids = np.where(scores_known >= score_thresh)
            _results_known[image_key] = {
                "boxes": boxes[box_ids, :],
                "scores": scores_known[box_ids, action_ids],
                "action_ids": action_ids + cls_offset
            }
        
        if info['vid'] in dataset.data_unknown['videos']:
            scores_unknown = scores[:, ids_unknown]
            scores_unknown = logits_to_scores(scores_unknown, multilabel=dataset.multilabel_action)
            scores_unknown = scores_unknown.numpy()  # (N, K) 
            
            # filtering with score threshold (unknown)
            box_ids, action_ids = np.where(scores_unknown >= score_thresh)
            _results_unknown[image_key] = {
                "boxes": boxes[box_ids, :],
                "scores": scores_unknown[box_ids, action_ids],
                "action_ids": action_ids + cls_offset
            }

    return _results_known, _results_unknown



def _prepare_gts_ind(dataset):
    _targets_known, _targets_unknown = {}, {}
    # get ground truth
    for vid, label, i, frame_id, box in dataset.samples_list:
        image_key = make_image_key(vid, frame_id)
        gt_boxes = np.array(box[None])  # (1, 4), box coordinates in raw resolution
        
        # coordinate normalization
        raw_resolution = dataset.data['resolution'][vid]  # (H, W)
        gt_boxes[:, [0, 2]] /= float(raw_resolution[1])  # Width
        gt_boxes[:, [1, 3]] /= float(raw_resolution[0])  # Height

        # label transformation
        if vid in dataset.data_known['videos']:
            gt_labels = [dataset.open_to_closed[label] + 1]  # single box, evaluator accept labels starting from 1
            _targets_known[image_key] = {
                "bbox": gt_boxes,
                "labels": gt_labels,
                'resolution': raw_resolution
            }
        
        if vid in dataset.data_unknown['videos']:
            gt_labels = [dataset.open_to_unseen[label] + 1]  # single box, evaluator accept labels starting from 1
            _targets_unknown[image_key] = {
                "bbox": gt_boxes,
                "labels": gt_labels,
                'resolution': raw_resolution
            }

    return _targets_known, _targets_unknown


def write_to_csv(detections, save_file, logger):
    # save detections into csv file
    with open(save_file, 'w') as f:
        writer = csv.writer(f, delimiter=',')
        for image_key, dets in detections.items():
            video_name, frame_id = image_key.split(",")[0], image_key.split(",")[1]
            boxes, scores, action_ids = dets['boxes'], dets['scores'], dets['action_ids']
            assert boxes.shape[0] == scores.shape[0] == action_ids.shape[0]
            for box, score, action_id in zip(boxes, scores, action_ids):
                box_str = ['{:.5f}'.format(cord) for cord in box]
                score_str = '{:.5f}'.format(score)
                writer.writerow([video_name, frame_id] + box_str + [action_id, score_str])
    logger.info("Detection results are saved into {}".format(save_file))

def update_base_novel_mAP(eval_res, vocabulary, iou_thr_list=[0.5]):
    """
    Update eval_res with base/novel mAP for given IoU thresholds.
    
    Supports:
      - eval_res = { 'frame_ap': {...}, 'video_ap': {...} }
      - eval_res = { 'frame_ap': {...} }
      - eval_res = { 'video_ap': {...} }
      - eval_res = { 'AP@0.5IOU/class1': 0.8, ... }  # flat dict
    """
    base_classes = set(vocabulary['closed'])
    novel_classes = set(vocabulary['open']) - base_classes

    # Check if eval_res has 'frame_ap' or 'video_ap' keys
    has_nested = any(k in eval_res for k in ['frame_ap', 'video_ap'])

    if has_nested:
        # Handle nested structure: process each sub-dict separately
        for key_name in ['frame_ap', 'video_ap']:
            if key_name not in eval_res or not isinstance(eval_res[key_name], dict):
                continue

            sub_dict = eval_res[key_name]
            _compute_and_update_base_novel(sub_dict, base_classes, novel_classes, iou_thr_list)
    else:
        # Assume eval_res is a flat AP dict (e.g., directly frame_ap content)
        _compute_and_update_base_novel(eval_res, base_classes, novel_classes, iou_thr_list)


def _compute_and_update_base_novel(ap_dict, base_classes, novel_classes, iou_thr_list):
    """Helper to compute and inject base/novel mAP into a single AP dict,
       and also compute the mAP over all classes.
    """
    for iou_thr in iou_thr_list:
        if isinstance(iou_thr, float):
            iou_str = f"{iou_thr:.10g}"
        else:
            iou_str = str(iou_thr)

        ap_token = f"AP@{iou_str}IOU/"
        mAP_key = f"mAP@{iou_str}IOU"
        pascal_mAP_key = f"PascalBoxes_Precision/mAP@{iou_str}IOU"

        base_map = novel_map = 0.0
        num_base = num_novel = 0

        # ----- 收集 base & novel AP -----
        for k, v in ap_dict.items():
            if ap_token in k:
                idx = k.find(ap_token)
                if idx != -1:
                    class_name = k[idx + len(ap_token):]
                    if class_name in base_classes:
                        base_map += v
                        num_base += 1
                    elif class_name in novel_classes:
                        novel_map += v
                        num_novel += 1

        # ----- 计算平均 -----
        if num_base > 0:
            base_map /= num_base
        if num_novel > 0:
            novel_map /= num_novel

        # 写入 base / novel
        ap_dict[f"{mAP_key}(base)"] = base_map
        ap_dict[f"{mAP_key}(novel)"] = novel_map
        ap_dict[f"{pascal_mAP_key}(base)"] = base_map
        ap_dict[f"{pascal_mAP_key}(novel)"] = novel_map

        # ====================================================
        # 所有类的平均值 PascalBoxes_Precision/mAP@ IOU
        # ====================================================
        total = 0.0
        count = 0

        if num_base > 0:
            total += base_map * num_base
            count += num_base
        if num_novel > 0:
            total += novel_map * num_novel
            count += num_novel

        if count > 0:
            all_map = total / count
        else:
            all_map = 0.0

        ap_dict[pascal_mAP_key] = all_map


def to_percent_in_dict(d):
    if isinstance(d, dict):
        return {k: to_percent_in_dict(v) for k, v in d.items()}
    elif isinstance(d, float):
        return round(d * 100, 2)  # ← 注意是 d，不是 v
    else:
        return d


def do_jhmdb_evaluation(dataset, predictions, output_folder, logger, metric='frame_ap', save_csv=False):
    import copy
    import numpy as np
    import json
    import os
    from pprint import pformat

    def convert_to_serializable(obj):
        import torch
        import numpy as np

        # Handle dict: recursively convert both keys and values
        if isinstance(obj, dict):
            new_dict = {}
            for k, v in obj.items():
                # Convert key
                if isinstance(k, (np.integer, np.bool_)):
                    k = k.item()  # converts to Python int/bool
                elif isinstance(k, np.floating):
                    k = float(k)
                elif isinstance(k, (torch.Tensor, np.ndarray)) and k.ndim == 0:
                    k = k.item()
                # Note: tuple keys will become problematic in JSON, but JHMDB usually uses str/int
                new_dict[k] = convert_to_serializable(v)
            return new_dict

        # Handle list/tuple
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(x) for x in obj]

        # Handle numpy scalar/array
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.bool_)):
            return int(obj) if isinstance(obj, np.integer) else bool(obj)
        elif isinstance(obj, np.floating):
            return float(obj)

        # Handle PyTorch scalar tensor
        elif isinstance(obj, torch.Tensor):
            if obj.numel() == 1:
                return obj.item()
            else:
                return obj.cpu().numpy().tolist()

        # Handle objects with __dict__ (fallback)
        elif hasattr(obj, '__dict__'):
            try:
                return str(obj)
            except Exception:
                return repr(obj)

        # Native JSON types
        elif isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj

        # Fallback: convert to string
        else:
            return str(obj)

    # Determine vocab
    if dataset.open_vocabulary:
        vocab = dataset.vocabulary['open'] if dataset.eval_open else dataset.vocabulary['closed']
    else:
        vocab = dataset.closed_set_classes

    spatial_only = False
    temporal_only = False
    iou_thresholds = [0.2, 0.5]

    debug_save_dict = {}  # collects intermediate data for saving

    def compute_mAP_for_iou_list(iou_thr_list):
        nonlocal debug_save_dict

        if metric == 'frame_ap':
            if dataset.eval_open and dataset.independent_eval:
                logger.info(f"[IND] Preparing independent open-set FRAME AP (IoUs={iou_thr_list})")

                _results_known, _results_unknown = prepare_preds_ind(
                    predictions, dataset, cls_offset=1, normalize=True
                )
                _targets_known, _targets_unknown = _prepare_gts_ind(dataset)

                debug_save_dict.update({
                    'frame_results_known': _results_known,
                    'frame_results_unknown': _results_unknown,
                    'frame_targets_known': _targets_known,
                    'frame_targets_unknown': _targets_unknown,
                    'GT_tube_known': getattr(dataset, 'data_known', None),
                    'GT_tube_unknown': getattr(dataset, 'data_unknown', None),
                })

                eval_known, eval_unknown = {}, {}

                if len(_results_known) > 0 or len(_targets_known) > 0:
                    logger.info("Eval frame-mAP on base classes:")
                    eval_known = frame_mAP_pascal(
                        _results_known, _targets_known,
                        dataset.vocabulary['closed'], logger,
                        iou_list=iou_thr_list
                    )

                if len(_results_unknown) > 0 or len(_targets_unknown) > 0:
                    logger.info("Eval frame-mAP on novel classes:")
                    vocab_novel = [dataset.vocabulary['open'][k] for k, v in dataset.open_to_unseen.items()]
                    eval_unknown = frame_mAP_pascal(
                        _results_unknown, _targets_unknown,
                        vocab_novel, logger,
                        iou_list=iou_thr_list
                    )

                eval_res_iou = {"frame_ap": {**to_percent_in_dict(eval_known),
                                             **to_percent_in_dict(eval_unknown)}}
                return eval_res_iou

            # normal frame AP
            logger.info(f"Preparing JHMDB results for frame_ap evaluation (IoUs={iou_thr_list}).")
            _results, _targets, _ = prepare_for_frame_ap(predictions, dataset, len(vocab))
            eval_res_iou = frame_mAP_pascal(_results, _targets, vocab, logger, iou_list=iou_thr_list)
            return {'frame_ap': to_percent_in_dict(eval_res_iou)}

        elif metric == 'video_ap':
            if dataset.eval_open and dataset.independent_eval:
                logger.info(f"[IND] Preparing independent open-set VIDEO AP (IoUs={iou_thr_list})")

                _results_known, _results_unknown = prepare_preds_ind(predictions, dataset)
                _results_known_tube = prediction_to_tubes(_results_known)
                _results_unknown_tube = prediction_to_tubes(_results_unknown)

                debug_save_dict.update({
                    'video_results_raw_known': _results_known,
                    'video_results_raw_unknown': _results_unknown,
                    'video_results_tubes_known': _results_known_tube,
                    'video_results_tubes_unknown': _results_unknown_tube,
                    'GT_tube_known': getattr(dataset, 'data_known', None),
                    'GT_tube_unknown': getattr(dataset, 'data_unknown', None),
                })

                logger.info("Eval video-mAP on base classes")
                eval_known = videoAP(dataset.data_known, _results_known_tube,
                                     thr=iou_thr_list, print_info=False,
                                     spatial_only=spatial_only, temporal_only=temporal_only)
                logger.info("Eval video-mAP on novel classes")
                eval_unknown = videoAP(dataset.data_unknown, _results_unknown_tube,
                                       thr=iou_thr_list, print_info=False,
                                       spatial_only=spatial_only, temporal_only=temporal_only)

                return {'video_ap': {**eval_known, **eval_unknown}}

            # normal video AP
            logger.info(f"Preparing JHMDB results for video_ap evaluation (IoUs={iou_thr_list}).")
            _results = prepare_for_video_ap(predictions, dataset)
            _results_pkl = prediction_to_tubes(_results)
            _targets_pkl = copy.deepcopy(dataset.data)
            _targets_pkl.update({'labels': vocab})

            eval_res_iou = videoAP(_targets_pkl, _results_pkl,
                                   thr=iou_thr_list, print_info=False,
                                   spatial_only=spatial_only, temporal_only=temporal_only)
            return {'video_ap': eval_res_iou}

        elif metric == 'frame_video_ap':
            if dataset.eval_open and dataset.independent_eval:
                logger.info(f"[IND] Preparing independent FRAME+VIDEO AP (IoUs={iou_thr_list})")

                # Frame part
                _results_known_f, _results_unknown_f = prepare_preds_ind(
                    predictions, dataset, cls_offset=1, normalize=True
                )
                _targets_known_f, _targets_unknown_f = _prepare_gts_ind(dataset)

                # Video part
                _results_known_v, _results_unknown_v = prepare_preds_ind(predictions, dataset)
                _results_known_v_tube = prediction_to_tubes(_results_known_v)
                _results_unknown_v_tube = prediction_to_tubes(_results_unknown_v)

                # debug_save_dict.update({
                #     'frame_results_known': _results_known_f,
                #     'frame_results_unknown': _results_unknown_f,
                #     'frame_targets_known': _targets_known_f,
                #     'frame_targets_unknown': _targets_unknown_f
                # })
                debug_save_dict.update({
                    'frame_results_known': _results_known_f,
                    'frame_results_unknown': _results_unknown_f,
                    'frame_targets_known': _targets_known_f,
                    'frame_targets_unknown': _targets_unknown_f,
                    'video_results_raw_known': _results_known_v,
                    'video_results_raw_unknown': _results_unknown_v,
                    'video_results_tubes_known': _results_known_v_tube,
                    'video_results_tubes_unknown': _results_unknown_v_tube,
                    'GT_tube_known': getattr(dataset, 'data_known', None),
                    'GT_tube_unknown': getattr(dataset, 'data_unknown', None),
                })

                # Frame eval
                eval_known_f, eval_unknown_f = {}, {}
                if len(_results_known_f) > 0:
                    logger.info("[IND] Frame-AP Base classes:")
                    eval_known_f = frame_mAP_pascal(
                        _results_known_f, _targets_known_f,
                        dataset.vocabulary['closed'], logger,
                        iou_list=iou_thr_list
                    )
                if len(_results_unknown_f) > 0:
                    logger.info("[IND] Frame-AP Novel classes:")
                    vocab_novel = [dataset.vocabulary['open'][k] for k, v in dataset.open_to_unseen.items()]
                    eval_unknown_f = frame_mAP_pascal(
                        _results_unknown_f, _targets_unknown_f,
                        vocab_novel, logger,
                        iou_list=iou_thr_list
                    )

                # Video eval
                logger.info("Eval video-mAP on base classes")
                eval_known_v = videoAP(dataset.data_known, _results_known_v_tube,
                                       thr=iou_thr_list, print_info=False,
                                       spatial_only=spatial_only, temporal_only=temporal_only)
                logger.info("Eval video-mAP on novel classes")
                eval_unknown_v = videoAP(dataset.data_unknown, _results_unknown_v_tube,
                                         thr=iou_thr_list, print_info=False,
                                         spatial_only=spatial_only, temporal_only=temporal_only)

                return {
                    'frame_ap': {**to_percent_in_dict(eval_known_f), **to_percent_in_dict(eval_unknown_f)},
                    'video_ap': {**eval_known_v, **eval_unknown_v}
                }

            # normal frame + video AP
            logger.info(f"Preparing JHMDB results for frame + video AP evaluation (IoUs={iou_thr_list}).")

            _results_frame, _targets_frame, _ = prepare_for_frame_ap(predictions, dataset, len(vocab))
            eval_frame = frame_mAP_pascal(_results_frame, _targets_frame, vocab, logger, iou_list=iou_thr_list)

            _results_video = prepare_for_video_ap(predictions, dataset)
            _results_video_pkl = prediction_to_tubes(_results_video)
            _targets_pkl = copy.deepcopy(dataset.data)
            _targets_pkl.update({'labels': vocab})
            eval_video = videoAP(_targets_pkl, _results_video_pkl,
                                 thr=iou_thr_list, print_info=False,
                                 spatial_only=spatial_only, temporal_only=temporal_only)

            return {
                'frame_ap': to_percent_in_dict(eval_frame),
                'video_ap': eval_video
            }

        else:
            raise ValueError(f"Unknown metric type: {metric}")

    # Run evaluation
    eval_res_iou = compute_mAP_for_iou_list(iou_thresholds)

    # Update base/novel mAP summary
    if dataset.open_vocabulary and dataset.eval_open:
        update_base_novel_mAP(eval_res_iou, dataset.vocabulary, iou_thr_list=iou_thresholds)

    logger.info('Evaluation results ({}):\n'.format(metric) + pformat(eval_res_iou, indent=2))

    # Write main log
    if output_folder:
        log_name = "result_ind.log" if dataset.eval_open and dataset.independent_eval else "result.log"
        if temporal_only:
            log_name = 'result_ind_temponly.log'
        if dataset.prior_boxes_test:
            log_name = log_name[:-4] + '_priorbox3.log'
        log_file_path = os.path.join(output_folder, log_name)
        with open(log_file_path, "w") as logf:
            logf.write("Evaluation results (metric: {})\n".format(metric))
            logf.write(pformat(eval_res_iou))

        # Save debug intermediate data only in independent eval mode
        if dataset.eval_open and dataset.independent_eval:
            debug_json_path = os.path.join(output_folder, "jhmdb_ind_data.json")
            serializable_debug = convert_to_serializable(debug_save_dict)
            with open(debug_json_path, 'w') as f:
                json.dump(serializable_debug, f, indent=2)
            logger.info(f"Saved debug intermediate data to {debug_json_path}")

    return eval_res_iou, predictions
