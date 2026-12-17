# CT Perfusion Stroke Lesion Segmentation

A senior-project research baseline for predicting follow-up infarct masks from admission CT perfusion (CTP). The study first compared six diffusion-weighted MRI (DWI) training configurations, then fine-tuned the validation-selected MedSAM2 2D model on CTP. The paired CTP model uses CBV, CBF and their mirrored maps. It uses non-contrast CT (NCCT) for brain masking and reflection alignment. Follow-up MRI supplies the training target and the evaluation reference. The prototype is for research use only.

## Results

The public ISLES'24 v7 cohort contains 149 cases. The project used a patient-disjoint split of 105 training, 22 validation and 22 internal held-out cases. The table gives mean patient-volume scores across the 22 internal held-out cases. The official challenge test cohort is a separate evaluation.

| Model input | Selected epoch | Full-volume Dice | Full-volume IoU |
| --- | ---: | ---: | ---: |
| Follow-up DWI, MedSAM2 2D + BCE/GDL | 32 | 0.6186 | 0.4837 |
| Admission CTP, CBV only | 21 | 0.0743 | 0.0413 |
| Admission CTP, CBV + CBF and both mirrors | 25 | 0.1860 | 0.1158 |

The selected DWI configuration achieved validation IoU 0.5577 and Dice 0.6838. The paired CTP configuration improved held-out Dice by 11.17 percentage points over CBV alone, while agreement with the follow-up reference remained limited. The CTP configurations differ in input channels, preprocessing, mirroring, projection and training duration. Scanner coverage and cross-modal alignment also affect the comparison.

- [Validation results for all eight configurations](benchmarks/validation.csv)
- [Held-out results, shared-coverage metrics and checkpoint hashes](benchmarks/heldout.json)
- [Training settings recorded for the selected epochs](benchmarks/training-protocol.json)

## Run the baseline

1. Follow the [reproduction guide](docs/reproducing.md) to set up Python, PyTorch, the external dataset and the pinned MedSAM2 checkout.
2. Rebuild local data records and train using the commands in the guide, or use a copy of the original run files supplied separately by the team.
3. Open [the prediction notebook](notebooks/04_view_dwi_predictions.ipynb) in JupyterLab to browse predictions or export a predicted mask and JSON report. The notebook requires a compatible trained checkpoint. The locked held-out evaluator requires the original selected checkpoints.

The release contains code, model settings, synthetic test fixtures and aggregate results. Dataset files, patient-level results, checkpoints and original run snapshots are obtained separately.

## Credits and terms

Senior Project SD5, Sirindhorn International Institute of Technology, Thammasat University. Project team: Natchanon Meechana, Phutharit Promin, Piyathida Sukniran, and Trin Kittacharoenchai. Advised by Dr. Somrudee Deepaisarn. [Project citation](CITATION.cff)

See the [third-party credits and licensing notes](docs/credits.md) for the dataset, MedSAM2, U-Net, Swin-Unet and related work.
