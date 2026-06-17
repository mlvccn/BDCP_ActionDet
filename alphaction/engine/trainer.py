import datetime
import logging
import os
import pprint
import time

import torch

from alphaction.utils.metric_logger import MetricLogger
from alphaction.engine.inference import inference
from alphaction.utils.comm import synchronize, reduce_dict, all_gather
from alphaction.structures.memory_pool import MemoryPool
import torch.nn as nn
import copy
import torch.distributed as dist
import json


def _format_iou_token(iou_thresh):
    if isinstance(iou_thresh, float):
        return f"{iou_thresh:.10g}IOU"
    return f"{iou_thresh}IOU"


def _extract_category_aps(ap_dict, iou_token):
    prefix = f'PascalBoxes_PerformanceByCategory/AP@{iou_token}/'
    return {
        key[len(prefix):]: value
        for key, value in ap_dict.items()
        if key.startswith(prefix)
    }


def _ensure_base_novel_map_keys(eval_res, dataset, iou_list):
    if dataset is None:
        return
    if not getattr(dataset, "open_vocabulary", False) or not getattr(dataset, "eval_open", False):
        return

    vocabulary = getattr(dataset, "vocabulary", None)
    if not isinstance(vocabulary, dict):
        return

    base_classes = set(vocabulary.get("closed", []))
    novel_classes = set(vocabulary.get("open", [])) - base_classes
    if not base_classes and not novel_classes:
        return

    for metric_name in ("frame_ap", "video_ap"):
        ap_dict = eval_res.get(metric_name)
        if not isinstance(ap_dict, dict):
            continue

        for iou_thresh in iou_list:
            iou_token = _format_iou_token(iou_thresh)
            base_key = f"PascalBoxes_Precision/mAP@{iou_token}(base)"
            novel_key = f"PascalBoxes_Precision/mAP@{iou_token}(novel)"
            if base_key in ap_dict and novel_key in ap_dict:
                continue

            categories = _extract_category_aps(ap_dict, iou_token)
            if not categories:
                continue

            base_values = [value for name, value in categories.items() if name in base_classes]
            novel_values = [value for name, value in categories.items() if name in novel_classes]

            ap_dict.setdefault(base_key, sum(base_values) / len(base_values) if base_values else 0.0)
            ap_dict.setdefault(novel_key, sum(novel_values) / len(novel_values) if novel_values else 0.0)

            total_key = f"PascalBoxes_Precision/mAP@{iou_token}"
            if total_key not in ap_dict:
                all_values = base_values + novel_values
                if all_values:
                    ap_dict[total_key] = sum(all_values) / len(all_values)


def do_train(
        model,
        data_loader,
        optimizer,
        scheduler,
        checkpointer,
        device,
        checkpoint_period,
        iter_per_epoch,
        arguments,
        tblogger,
        start_val,
        val_period,
        dataset_names_val,
        data_loaders_val,
        vocabularies_val,
        distributed,
        frozen_backbone_bn,
        output_folder,
        metric='frame_ap'
):
    logger = logging.getLogger("alphaction.trainer")
    logger.info("Start training")
    meters = MetricLogger(delimiter="  ")
    max_iter = len(data_loader)
    start_iter = arguments["iteration"]
    person_pool = arguments["person_pool"]
    model.train()
    if frozen_backbone_bn:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm3d):
                m.eval()
    start_training_time = time.time()
    end = time.time()
    losses_reduced = torch.tensor(0.0)

    # val_in_train(
    #             model,
    #             dataset_names_val,
    #             data_loaders_val,
    #             vocabularies_val,
    #             tblogger,
    #             start_iter,
    #             distributed,
    #             output_folder,
    #             metric=metric)
    # model.train()
    # if frozen_backbone_bn:
    #     for m in model.modules():
    #         if isinstance(m, nn.BatchNorm3d):
    #             m.eval()
    # torch.cuda.empty_cache()


    extras = {'prior_map': data_loader.dataset.prior_map.to(device)} if data_loader.dataset.use_prior_map else {}
    for iteration, (slow_video, fast_video, whwh, boxes, labels, metadata, idx) in enumerate(data_loader, start_iter):
        data_time = time.time() - end
        iteration = iteration + 1
        arguments["iteration"] = iteration
        if iteration < 10:
            torch.cuda.empty_cache()
        slow_video = slow_video.to(device)
        if fast_video is not None:
            fast_video = fast_video.to(device)
        whwh = whwh.to(device)
        
        if data_loader.dataset.prior_boxes_init == 'gt':
            extras.update({'prior_boxes': boxes})
        elif data_loader.dataset.prior_boxes_init in ['det', 'rand']:
            extras.update({'prior_boxes': [info['extra_boxes'] for info in metadata]})
        loss_dict  = model(slow_video, fast_video, whwh, boxes, labels, extras)
        losses = sum(loss_dict.values()) / len(loss_dict)

        # reduce losses over all GPUs for logging purposes
        loss_dict["total_loss"] = losses.detach().clone()
        loss_dict_reduced = reduce_dict(loss_dict)

        meters.update(**loss_dict_reduced)
        losses_reduced = loss_dict_reduced.pop("total_loss")

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        batch_time = time.time() - end
        end = time.time()
        meters.update(time=batch_time, data=data_time)

        eta_seconds = meters.time.global_avg * (max_iter - iteration)
        eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))

        if iteration % 20 == 0 or iteration == max_iter:
            meter_info = ''.join([k.strip() + '), ' for k in str(meters).split(") ") 
                                  if not k.split(':')[0].split('_')[-1].isdigit()])  # remove redundent info
            logger.info(
                meters.delimiter.join(["eta: {eta}", "iter: {iter}/{max_iter}", "{meters}", "lr: {lr:.9f}",]).format(
                    eta=eta_string, iter=iteration, max_iter=max_iter, meters=meter_info, lr=optimizer.param_groups[0]["lr"]
                ))
            if tblogger is not None:
                for name, meter in meters.meters.items():
                    tblogger.add_scalar(name, meter.median, iteration)
                tblogger.add_scalar("lr", optimizer.param_groups[0]["lr"], iteration)

        scheduler.step()

        if iteration % checkpoint_period == 0:
            checkpointer.save("model_{:07d}".format(iteration), **arguments)
            if iter_per_epoch > 0 and iteration % iter_per_epoch == 0:
                checkpointer.prune_subepoch_checkpoints(iteration, iter_per_epoch)

        if iteration == max_iter:
            arguments.pop("person_pool", None)
            checkpointer.save("model_final", **arguments)

        # if True:
        if dataset_names_val and iteration > start_val and iteration % val_period == 0:
            optimizer.zero_grad()
            torch.cuda.empty_cache()
            # do validation
            val_in_train(
                model,
                dataset_names_val,
                data_loaders_val,
                vocabularies_val,
                tblogger,
                iteration,
                distributed,
                output_folder,
                metric=metric,
            )
            model.train()
            if frozen_backbone_bn:
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm3d):
                        m.eval()
            torch.cuda.empty_cache()
            end = time.time()

    total_training_time = time.time() - start_training_time
    total_time_str = str(datetime.timedelta(seconds=total_training_time))
    logger.info(
        "Total training time: {} ({:.4f} s / it)".format(
            total_time_str, total_training_time / (max_iter)
        )
    )


def backup_train_vocab(text_encoder):
    # backup vocabulary
    vocabulary_train = copy.deepcopy(text_encoder.text_data)

    # backup embeddings
    class_embeddings_train = None
    if hasattr(text_encoder, 'class_embedding'):  # defined in CLIP backbone.text_encoder
        class_embeddings_train = text_encoder.class_embedding.clone()

    elif hasattr(text_encoder, 'vocab_token_embeddings'):  # defined in CLIPViP backbone.text_encoder
        class_embeddings_train = copy.deepcopy(text_encoder.vocab_token_embeddings)

    return vocabulary_train, class_embeddings_train


def val_in_train(
    model,
    dataset_names_val,
    data_loaders_val,
    text_val,
    tblogger,
    iteration,
    distributed,
    output_folder,
    metric='frame_ap',   # 'frame_ap' / 'video_ap' / 'frame_video_ap'
):

    if distributed:
        model_val = model.module
    else:
        model_val = model

    for i, (dataset_name, data_loader_val) in enumerate(zip(dataset_names_val, data_loaders_val)):

        # ----------- 设置开放词表 ----------- #
        if len(text_val) > 0:
            text_train, class_embeddings_train = backup_train_vocab(model_val.backbone.text_encoder)
            model_val.backbone.text_encoder.set_vocabulary(text_val[i])

        # ----------- 执行 inference ----------- #
        eval_res = inference(model_val, data_loader_val, dataset_name,
                             output_folder=output_folder, metric=metric)
        

        # 检查 rank
        rank = dist.get_rank() if distributed else 0
        if distributed and rank != 0:
            # ----------- 恢复训练词表 ----------- #
            if len(text_val) > 0:
                model_val.backbone.text_encoder.set_vocabulary(text_train, embeddings=class_embeddings_train)
            return
        eval_res, _ = eval_res  # 假设返回 (dict, None)

        # Normalize AVA evaluation outputs so the downstream parsing logic can
        # handle both flat dicts (frame_ap/video_ap) and nested dicts.
        if metric in ['frame_ap', 'video_ap'] and metric not in eval_res:
            eval_res = {metric: eval_res}
        # 根据 metric 选择用于提取 IoU 的源字典
        if metric == 'frame_ap':
            ap_dict_to_parse = eval_res['frame_ap']
        elif metric == 'video_ap':
            ap_dict_to_parse = eval_res['video_ap']
        elif metric == 'frame_video_ap':
            # 任选其一，因为 IoU 阈值应该一致（如 0.2, 0.5）
            ap_dict_to_parse = eval_res['frame_ap']  # 或 eval_res['video_ap']
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        # 提取所有 IoU 阈值
        iou_set = set()
        for k in ap_dict_to_parse.keys():
            if '/AP@' in k:
                start = k.find('@') + 1
                end = k.find('IOU')
                if start > 0 and end > start:  # 确保位置合法
                    try:
                        iou_val = float(k[start:end])
                        iou_set.add(iou_val)
                    except (ValueError, IndexError):
                        continue

        iou_list = sorted(iou_set)
        _ensure_base_novel_map_keys(eval_res, getattr(data_loader_val, "dataset", None), iou_list)

        # ============ 遍历每个 IoU ============
        for iou_thresh in iou_list:
            iou_str = _format_iou_token(iou_thresh)

            # --- TensorBoard Logging --- #
            if tblogger is not None:
                try:
                    if metric in ['frame_ap', 'video_ap']:
                        key = f'PascalBoxes_Precision/mAP@{iou_str}'
                        if key in eval_res[metric]:
                            total_mAP = eval_res[metric][key]
                            tblogger.add_scalar(f"{dataset_name}_{metric}_mAP@{iou_thresh}IOU",
                                                total_mAP, iteration)
                    elif metric == 'frame_video_ap':
                        frame_key = f'PascalBoxes_Precision/mAP@{iou_str}'
                        fmAP = eval_res['frame_ap'].get(frame_key, None)
                        vmAP = eval_res['video_ap'].get(frame_key, None)
                        if fmAP is not None:
                            tblogger.add_scalar(f"{dataset_name}_frame_mAP@{iou_thresh}IOU", fmAP, iteration)
                        if vmAP is not None:
                            tblogger.add_scalar(f"{dataset_name}_video_mAP@{iou_thresh}IOU", vmAP, iteration)
                except Exception as e:
                    print(f"[Warning] TensorBoard logging failed: {e}")

            # --- 保存 JSON --- #
            eval_json_file_path = os.path.join(output_folder, f'{dataset_name}_eval_results.json')

            def _extract_category_aps(ap_dict, iou_str):
                """从单个 AP 字典中提取 per-category AP"""
                prefix = f'PascalBoxes_PerformanceByCategory/AP@{iou_str}/'
                categories = {}
                for k, v in ap_dict.items():
                    if k.startswith(prefix):
                        cat_name = k[len(prefix):]
                        categories[cat_name] = v
                return categories

            try:
                if metric in ['frame_ap', 'video_ap']:
                    ap_dict = eval_res[metric]
                    categories = _extract_category_aps(ap_dict, iou_str)
                    total_mAP = {
                        f'{metric}_mAP@{iou_thresh}IOU': ap_dict.get(f'PascalBoxes_Precision/mAP@{iou_str}', None),
                        f'{metric}_mAP(base)@{iou_thresh}IOU': ap_dict.get(f'PascalBoxes_Precision/mAP@{iou_str}(base)', None),
                        f'{metric}_mAP(novel)@{iou_thresh}IOU': ap_dict.get(f'PascalBoxes_Precision/mAP@{iou_str}(novel)', None),
                    }
                elif metric == 'frame_video_ap':
                    # Extract per-category APs for this IoU
                    frame_cat = {}
                    video_cat = {}
                    frame_prefix = f'PascalBoxes_PerformanceByCategory/AP@{iou_str}/'
                    video_prefix = f'PascalBoxes_PerformanceByCategory/AP@{iou_str}/'

                    for k, v in eval_res['frame_ap'].items():
                        if k.startswith(frame_prefix):
                            frame_cat[k[len(frame_prefix):]] = v

                    for k, v in eval_res['video_ap'].items():
                        if k.startswith(video_prefix):
                            video_cat[k[len(video_prefix):]] = v

                    categories = {'frame_ap': frame_cat, 'video_ap': video_cat}

                    total_mAP = {
                        f'frame_mAP@{iou_thresh}IOU': eval_res['frame_ap'].get(f'PascalBoxes_Precision/mAP@{iou_str}', None),
                        f'frame_mAP(base)@{iou_thresh}IOU': eval_res['frame_ap'].get(f'PascalBoxes_Precision/mAP@{iou_str}(base)', None),
                        f'frame_mAP(novel)@{iou_thresh}IOU': eval_res['frame_ap'].get(f'PascalBoxes_Precision/mAP@{iou_str}(novel)', None),
                        f'video_mAP@{iou_thresh}IOU': eval_res['video_ap'].get(f'PascalBoxes_Precision/mAP@{iou_str}', None),
                        f'video_mAP(base)@{iou_thresh}IOU': eval_res['video_ap'].get(f'PascalBoxes_Precision/mAP@{iou_str}(base)', None),
                        f'video_mAP(novel)@{iou_thresh}IOU': eval_res['video_ap'].get(f'PascalBoxes_Precision/mAP@{iou_str}(novel)', None),
                    }
            except Exception as e:
                print(f"[Warning] Failed to parse eval_res for IoU {iou_thresh}: {e}")
                categories = {}
                total_mAP = None

            result_to_save = {
                'iteration': iteration,
                'dataset_name': dataset_name,
                'metric': metric,
                'iou_thresh': iou_thresh,
                'total_mAP': total_mAP,
                'categories_AP': categories
            }

            # 读取并追加到 JSON
            existing_data = []
            if os.path.exists(eval_json_file_path) and os.path.getsize(eval_json_file_path) > 0:
                try:
                    with open(eval_json_file_path, 'r') as f:
                        existing_data = json.load(f)
                except Exception as e:
                    print(f"[Warning] Failed to read existing JSON: {e}")
                    existing_data = []

            existing_data.append(result_to_save)
            with open(eval_json_file_path, 'w') as f:
                json.dump(existing_data, f, indent=4)

            print(f"Results for iteration {iteration}, IoU={iou_thresh} have been saved to {eval_json_file_path}.")

        # ----------- 恢复训练词表 ----------- #
        if len(text_val) > 0:
            model_val.backbone.text_encoder.set_vocabulary(text_train, embeddings=class_embeddings_train)
