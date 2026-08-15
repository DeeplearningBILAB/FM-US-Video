# Dataset

This folder is empty on purpose. Put ultrasound needle data under `data/` before training or inference. Do not commit images, videos, or labels.

Run all commands from the `FM_Video` folder.

## 1. Training data (required for LoRA training)

COCO format, one folder per PA case. Default cases in `configs/needle_ultrasound_config.yaml`:

```text
data/PA/20221102-200912/train/_annotations.coco.json
data/PA/20221102-200912/train/<images>
data/PA/20221102-200912/valid/_annotations.coco.json
data/PA/20221102-200912/valid/<images>

data/PA/20221102-202812/...
data/PA/20221025-221803/...
data/PA/20221025-225137/...
data/PA/20221102-212102/...
```

Each `train/` and `valid/` split needs:

- `_annotations.coco.json`
- the image files listed in that JSON

Category id `1` should be the needle class.

If your export is Roboflow per-image JSON, convert first:

```powershell
python convert_roboflow_to_coco.py
```

## 2. Videos (for video inference / QC)

Place MP4 files directly in `data/`:

```text
data/video_912.mp4
data/unseen_video_540.mp4
data/unseen_video_826.mp4
```

Example:

```powershell
python video_inference.py --config configs/needle_ultrasound_config.yaml --weights outputs/needle_ultrasound_5sets_train80_val20/best_lora_weights.pt --video data/video_912.mp4 --output outputs/video_912_mask_only.mp4 --prompt needle --threshold 0.1
```

## 3. Extra evaluation sets (optional)

```text
data/200912/                          # image folder
data/210826/                          # unseen images (optional COCO json)
data/223540/                          # unseen images (optional COCO json)
data/invivo_human/                    # images
data/invivo_human/label/              # in-vivo labels, if you have them
data/test/test_set.npz
data/exp_set_sequence_21/exp_set_sequence_21.npz
data/exp_set_sequence_21/Sequence21_label/*.mat
data/exp_set_sequence_23/exp_set_sequence_23.npz
data/exp_set_sequence_23/New_labels_XH/*.mat
```

## 4. Trained weights

After training, weights are written to:

```text
outputs/needle_ultrasound_5sets_train80_val20/best_lora_weights.pt
```

If you already have a checkpoint, put `best_lora_weights.pt` in that same path (or pass `--weights` explicitly).
