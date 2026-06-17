import os
import argparse
import torch
import numpy as np
import cv2
import logging

import sys
sys.path.append(os.path.join(os.path.dirname(__file__)))
from alphaction.config import cfg
from alphaction.dataset import make_data_loader
import alphaction.dataset.datasets.utils as utils
from alphaction.dataset.datasets.evaluation.jhmdb.jhmdb_eval import prepare_preds_ind as prepare_jhmdb_preds
from alphaction.utils.visualize import annotate, video_to_gif
from alphaction.utils.random_seed import set_seed


def parse_dets(result, vocab):
    det_boxes = result['boxes']
    det_actions = result['action_ids']
    scores = result['scores']
    pred_cls = det_actions[scores.argmax(axis=-1)]
    pred_action = vocab[pred_cls]
    pred_box = det_boxes[pred_cls]
    pred_score = scores[pred_cls]
    return pred_box, pred_action, pred_score


def visualize_detections(video_path, gt_data, detections, vocab, outdir, num_per_cls=1, videos_to_save=None, img_fmt="{:0>5}.png", fps_vis=5):
    if videos_to_save is None:
        videos_to_save = []
    os.makedirs(outdir, exist_ok=True)

    for gt_label in gt_data['labels']:
        all_vids = [vid for vid in gt_data['videos'] if gt_label in vid]
        if len(videos_to_save) > 0:
            vis_vids = [vid for vid in videos_to_save if vid.split('/')[0] == gt_label]
        else:
            vis_vids = np.random.choice(all_vids, num_per_cls).tolist()

        all_dets = {img_key: dets for img_key, dets in detections.items() if img_key.split(',')[0] in vis_vids}
        all_gts = [(vid, list(gts.keys())[0], list(gts.values())[0][0]) for vid, gts in gt_data['gttubes'].items() if vid in vis_vids]

        for vid, gt_action, box_tube in all_gts:
            vis_video = []
            image_paths = [os.path.join(video_path, vid, img_fmt.format(int(frame))) for frame in box_tube[:, 0]]
            imgs = utils.retry_load_images(image_paths, backend='cv2')

            frame_ids = []
            for frame, fid_box in zip(imgs, box_tube):
                annotated_frame = annotate(
                    image_source=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    boxes=fid_box[None, 1:5],
                    normalized=False,
                    phrases=[vid.split('/')[0]],
                    is_xyxy=True,
                    color=(255, 255, 0),
                    set_text_color='black'
                )
                img_key = "%s,%05d" % (vid, float(fid_box[0]))
                if img_key in all_dets:
                    pred_box, pred_action, pred_score = parse_dets(all_dets[img_key], vocab)
                    annotated_frame = annotate(
                        image_source=cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        boxes=pred_box[None],
                        normalized=False,
                        logits=torch.tensor([pred_score]),
                        phrases=[pred_action],
                        is_xyxy=True,
                        set_text_color='white',
                        color=(0, 0, 255)
                    )

                    vis_video.append(annotated_frame)
                    frame_ids.append(int(fid_box[0]))

            gif_file = os.path.join(outdir, vid.replace("/", '-') + '_vis.gif')
            video_to_gif(vis_video, gif_file, fps=fps_vis, toBGR=True)


def main():
    parser = argparse.ArgumentParser(description="PyTorch Detection Inference")
    parser.add_argument(
        "--config-file",
        default="config_files/jhmdb/bdcp_e2e.yaml",
        metavar="FILE",
        help="path to config file",
    )
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument(
        "--seed",
        type=int,
        default=2,
        help="Manual seed at the begining."
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )

    args = parser.parse_args()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(args.seed, 0, 1)

    data_loaders_test, vocabularies_test, _ = make_data_loader(cfg, is_train=False)
    dataset = data_loaders_test[0].dataset
    open_vocabulary = list(vocabularies_test[0].keys())

    inf_folder = "inference" if not cfg.TEST.SMALL_OPEN_WORLD else "inference_small"
    output_folder = os.path.join(cfg.OUTPUT_DIR, inf_folder, cfg.DATA.DATASETS[0])
    pred_file = os.path.join(output_folder, 'predictions.pth')
    assert os.path.exists(pred_file)
    predictions = torch.load(pred_file)

    vis_dir = os.path.join(output_folder, 'vis')
    os.makedirs(vis_dir, exist_ok=True)

    vocab_base = [open_vocabulary[open_id] for open_id in dataset.open_to_closed.keys()]
    vocab_novel = [open_vocabulary[open_id] for open_id in dataset.open_to_unseen.keys()]

    dets_base, dets_novel = prepare_jhmdb_preds(predictions, dataset)
    img_fmt = "{:0>5}.png"
    fps_vis = 5

    videos_to_save = []

    visualize_detections(
        dataset.video_path,
        dataset.data_known,
        dets_base,
        vocab_base,
        outdir=os.path.join(vis_dir, 'base'),
        videos_to_save=videos_to_save,
        num_per_cls=2,
        img_fmt=img_fmt,
        fps_vis=fps_vis
    )

    visualize_detections(
        dataset.video_path,
        dataset.data_unknown,
        dets_novel,
        vocab_novel,
        outdir=os.path.join(vis_dir, 'novel'),
        videos_to_save=videos_to_save,
        num_per_cls=2,
        img_fmt=img_fmt,
        fps_vis=fps_vis
    )


if __name__ == '__main__':
    main()
