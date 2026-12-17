# Reproducing the study

## Python and external files

Use Python 3.11, Git and a PyTorch build for your device. Create and activate a virtual environment using `python -m venv .venv`. Use `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux/macOS. Install matching PyTorch and torchvision builds from the [PyTorch installer](https://pytorch.org/get-started/locally/). Then run the following from the repository root.

```sh
python -m pip install -r requirements-notebook.txt
git clone https://github.com/bowang-lab/MedSAM2.git ../external_tools/MedSAM2
git -C ../external_tools/MedSAM2 checkout 332f30d420f1d1b08e2a79b3ae6a602458808383
python scripts/download_medsam2.py
```

For terminal-only use, install `requirements.txt`. The MedSAM2 downloader uses the exact upstream revision and verifies the SHA-256 before installing the file in `pretrained_ckpt/`. The Swin-Unet run also needs the [Swin-T ImageNet-1K checkpoint](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth). Save it as `pretrained_ckpt/swin_tiny_patch4_window7_224.pth`. The trainer checks the hash in its config.

Obtain the [ISLES'24 v7 dataset](https://zenodo.org/records/17652035) from its source and extract it next to this checkout. The code expects the original case structure from the study.

```text
parent/
  <this checkout>/
  external_tools/MedSAM2/
  train/
    derivatives/<subject>/ses-01/perfusion-maps/
    derivatives/<subject>/ses-02/
    raw_data/<subject>/ses-01/
```

DWI and its follow-up lesion mask come from `derivatives/<subject>/ses-02/`, with filenames ending in `_ses-02_space-ncct_dwi.nii.gz` and `_ses-02_space-ncct_lesion-msk.nii.gz`. CTP uses aligned CBV and CBF from the `perfusion-maps/` directory. Paired CTP preparation also uses NCCT from `raw_data/`. Keep data and generated files outside the public Git history.

## Prepare local records

```sh
python scripts/prepare_dwi_data.py
python src/dwi_segmentation/train_ctp.py --prepare-manifest
python src/dwi_segmentation/train_ctp_pair.py --prepare
```

The DWI script verifies the exact split digest, checks geometry, and regenerates the 6,185 training slices using normalized DWI input. Use `--split-only` to verify the split without reading scan content. The two CTP commands recreate the shared-slice index and paired preprocessing cache using training and validation cases. Run the paired preparation before opening the paired prediction notebook. Outputs are generated locally under `configs/` and `outputs/`.

## Train

Run each command from the repository root with the selected virtual environment active. For the reported DWI runs, the training cap was 50 epochs, capped further by validation early stopping when it applied. The training output directories below are local.

```sh
python src/dwi_segmentation/train_shuffled.py --epochs 50 --run-dir experiments/dwi_medsam2_2411_letterbox512_batch16_shuffled_seed42
python src/dwi_segmentation/train_unet_batched.py --epochs 50 --run-dir experiments/dwi_unet_letterbox512_batch16_shuffled_seed42
python src/dwi_segmentation/train_swin_batched.py --epochs 50 --run-dir experiments/dwi_swin_unet_letterbox512_batch16_shuffled_seed42
python src/dwi_segmentation/train_25d.py --epochs 50 --run-dir experiments/dwi_medsam2_2411_25d_letterbox512_batch16_shuffled_seed42
python src/dwi_segmentation/train_gdl.py --smoothing 1 --epochs 50 --run-dir experiments/dwi_medsam2_2411_letterbox512_batch16_shuffled_gdl_smooth1_seed42
python src/dwi_segmentation/train_gdl.py --config configs/medsam2_dwi_25d.json --smoothing 1 --epochs 50 --run-dir experiments/dwi_medsam2_2411_25d_letterbox512_batch16_shuffled_gdl_smooth1_seed42
```

The CTP trainers default to the `best.pt` from the DWI 2D GDL +1 run. You can also pass `--dwi-checkpoint` explicitly. These commands reproduce the completed epoch limits for the two reported CTP runs.

```sh
python src/dwi_segmentation/train_ctp.py --modality cbv --epochs 23 --run-dir experiments/ctp_medsam2_2d_cbv_gdl_smooth1_seed42
python src/dwi_segmentation/train_ctp_pair.py --epochs 35 --run-dir experiments/ctp_medsam2_2d_cbv_cbf_fixed_window_mirror_gdl_smooth1_seed42
```

Accelerator choice and package versions can affect training and inference numerics. The report selected each checkpoint by mean validation IoU and used a fixed probability threshold of 0.50. See [the validation table](../benchmarks/validation.csv) for the recorded selected and completed epochs.

## Review and evaluate

For the paired CTP demo, run `python -m jupyterlab` and open `notebooks/04_view_dwi_predictions.ipynb`. Run its setup and checkpoint cells, then select a patient and load the prediction. Use the paired viewer's **Export case** button to save a local NIfTI mask and JSON report. A new paired run can be reviewed using its own checkpoint and preparation records.

The held-out evaluator is locked to the three original validation-selected checkpoints and their hashes. Place the original runs under `experiments/` with the names listed in [the held-out summary](../benchmarks/heldout.json). Use the original config snapshots with each run. DWI review accepts relocated files after checking authentic snapshots, while CTP manifest hashes must match the recorded files for exact replay. Retrieve the matching study records from the team if regeneration on your environment yields different byte hashes. The optional `--check-validation` path also needs the original selected epoch's validation report.

```sh
python scripts/evaluate_heldout.py --device auto --output-dir outputs/heldout-replay
```

## Run tests

This command works from the repository root on a standard Python 3.11 shell. Optional XPU/CUDA or pretrained-weight integration tests skip when their prerequisites are missing.

```sh
python -c "import sys, unittest, torch; sys.path.insert(0, 'src'); torch.set_num_threads(2); unittest.main(module=None, argv=['unittest', 'discover', '-s', 'tests'])"
```
