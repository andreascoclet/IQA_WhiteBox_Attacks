## White-Box Adversarial Attacks on Image Quality Metrics: PAQ-2-PIQ and TOPIQ

Modern No-reference image quality metrics (NR-IQA) are neural networks, so a small change to the pixels can raise
the predicted score without making the image better. This project attacks two NR-IQA metrics,
**PAQ-2-PIQ** and **TOPIQ** (`topiq_nr`), with four white-box methods (**FGSM**, **I-FGSM**, **Masked FGSM**
and a **Universal Adversarial Patch**), and measures how much of the gain survives JPEG compression.

### Setup
```bash
conda create -n iqa_attacks python=3.10 -y
conda activate iqa_attacks
pip install -r requirements.txt
python utils/download_data.py
```
- Download `RoIPoolModel.pth` into `models/weights/` (see [models/README.md](models/README.md)).
- A CUDA GPU is recommended, especially for UAP training. Every script takes `--device` (default `cuda:0`).

All commands are run from the repository root.

### Quick check
```bash
bash scripts/smoke_test.sh cpu      # 1 epoch UAP on prey_images, 2 test images; checks the whole pipeline
```

### Full pipeline
```bash
bash scripts/run_all.sh cuda:0
```
or step by step:
```bash
# 1. Train one UAP per metric
python uap_train_script.py --metric paq2piq
python uap_train_script.py --metric topiq

# 2. Evaluate each of the 8 pairs (attack: fgsm | ifgsm | masked_fgsm | uap)
python test.py --metric paq2piq --attack ifgsm
python test.py --metric topiq   --attack uap

# 3. Tables, plots, examples
python summarize_results.py
python plot_results.py
python visualize_examples.py --eps 8
```
Optional transfer test (attack one metric, score with the other): `bash scripts/run_transfer.sh`
or `python test.py --metric paq2piq --eval_metric topiq --attack ifgsm`.

### Results
**Relative gain `G(q)` against JPEG quality**, averaged over images and eps (see [Evaluation](#evaluation)).
I-FGSM gives the largest gain at high quality on both metrics, and the gain shrinks as compression gets stronger.
On TOPIQ, the UAP lowers the score for most JPEG qualities.

![Relative gain vs JPEG quality](results/plots/gain_vs_jpeg_quality.png)

**Score, SSIM and PSNR against the pixel limit eps.** Masked FGSM is the least visible attack (SSIM above 0.99),
but its score, averaged over eps, is less than half that of I-FGSM.

![Score, SSIM and PSNR vs eps](results/plots/score_ssim_psnr_vs_eps.png)



### Examples
One image attacked at eps = 8/255. Top row: the clean and attacked images with the predicted score (no JPEG compression).
Bottom row: the Sobel mask and the amplified differences.

**PAQ-2-PIQ**

![Attacks on PAQ-2-PIQ](results/examples/paq2piq/611f453c4bb616b9_eps8.png)

**TOPIQ**

![Attacks on TOPIQ](results/examples/topiq/611f453c4bb616b9_eps8.png)

More examples are in [results/examples/](results/examples/).

### Report
The report is in [reports/paper/](reports/paper/).

### Common interfaces
- Metric: `model(x)` takes `[B,3,H,W]` in `[0,1]` and returns `[B]`, differentiable; higher is better.
  Metric ranges: PAQ-2-PIQ 150, TOPIQ 1.
- Gradient attacks: `attack(image, model, metric_range=..., device=..., eps=...)` returns the adversarial
  image `[1,3,H,W]` clipped to `[0,1]`. All of them minimize `1 - M(x_adv) / metric_range`.
- UAP: `attack(image, uap_patch, device=..., eps=...)`, where `uap_patch = read_uap_patch(path)`.
  The patch is trained in `[-0.1, 0.1]` and scaled by `eps / 0.1` when applied.

### Evaluation 
| Setting | Value |
|---|---|
| Pixel limits eps | 2, 4, 8, 10 / 255 |
| JPEG quality q | 5, 10, 20, ..., 90, 100 |
| FGSM | 1 step of size eps |
| I-FGSM | 10 iterations, alpha = 1/255 |
| Masked FGSM | 10 iterations, alpha = 1/255, dilated Sobel mask |
| UAP | 256x256 patch trained on the same metric, tiled, scaled to eps |

For each image, eps and q: `G(q) = (M(JPEG(x_adv)) - M(JPEG(x))) / M(JPEG(x))`.
The **score** is the area under `G(q)` for q from 5 to 100 (trapezoid rule), averaged over eps and images;
score / 95 is the average relative gain. SSIM and PSNR are computed between the clean and attacked images
before compression, and time is the mean time of one attack call (UAP training time is listed separately).

`test.py` stores one row per (image, eps) with the score, SSIM, PSNR, time and `G(q)` for every q, so all
tables and plots are rebuilt from `results/csv/` without rerunning the attacks.

### Notes
- JPEG compression converts RGB to BGR before `cv2.imencode`, so chroma subsampling uses the right channels.
- The attacked image is re-limited to `[-eps, eps]` around the clean image in `test.py`, whatever the attack returns.
- Based on the AIMasters IQA adversarial attacks seminar [IQA_Adversarial_Attacks_Seminar](https://github.com/X1716/IQA_Adversarial_Attacks_Seminar).
