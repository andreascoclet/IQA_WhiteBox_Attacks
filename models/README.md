# Models

## `weights/`
- `RoIPoolModel.pth`: PAQ-2-PIQ weights (ResNet-18 + RoI pooling). Not in git (~141 MB), download it from the
  [official PaQ-2-PiQ release](https://github.com/baidut/PaQ-2-PiQ/releases/tag/v1.0) (run from the repository root):
  ```bash
  mkdir -p models/weights
  wget -O models/weights/RoIPoolModel.pth https://github.com/baidut/PaQ-2-PiQ/releases/download/v1.0/RoIPoolModel-fit.10.bs.120.pth
  ```
- TOPIQ (`topiq_nr`) weights are downloaded automatically by `pyiqa` on first use.

## `uap/`
Trained Universal Adversarial Patches, written by `uap_train_script.py`:
- `uap_<metric>.npy`: exact patch, float32 `[256, 256, 3]`, values in `[-0.1, 0.1]` (used by `test.py`).
- `uap_<metric>.png`: the same patch saved as `(patch + 0.5) * 255`, for viewing.
- `uap_<metric>_train_info.json`: training time and settings (reported separately from attack time).
