"""Evaluate validation-selected DWI and CTP checkpoints on the frozen test split."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform
import torch
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from dwi_segmentation.ctp_dataset import _case_paths, _check_grid, _patient_split, PERCENTILE
from dwi_segmentation.ctp_pair import (
    WINDOWS, _read_ras, brain_mask_from_ncct, fit_reflection, window_slice,
)
from dwi_segmentation.dataset import plan_ras_orientation
from dwi_segmentation.medsam2_25d import build_model_for_settings, dataset_for_settings
from dwi_segmentation.metrics import ForegroundOverlapAccumulator
from dwi_segmentation.review_provenance import check_review_dataset_records
from dwi_segmentation.spatial import letterbox_pair, restore_source_grid
from dwi_segmentation.train_ctp_pair import MedSAM2CtpPairModel
from dwi_segmentation.utils import load_checkpoint, select_device, write_json


# Fix the report candidates before reading any test outcomes. The epochs were
# selected on validation IoU, with Dice taken from the same checkpoint.
RUNS = {
    'dwi': ('dwi_medsam2_2411_letterbox512_batch16_shuffled_gdl_smooth1_seed42', 32,
            '8ee1b36223d686d8bf72338ca014e5c8be55f51ac7f74a768f30d89fb954ebe8'),
    'ctp-cbv': ('ctp_medsam2_2d_cbv_gdl_smooth1_seed42', 21,
                '56056072434decfd6dcb10d830955e1f739a046ec1abe6477c14a4992c258525'),
    'ctp-paired': ('ctp_medsam2_2d_cbv_cbf_fixed_window_mirror_gdl_smooth1_seed42', 25,
                   '9b7524cadc440156856e22038c847337ae6cf6a8025ad9ae81c1ddaf0aa69506'),
}
CHECK_SUBJECT = 'sub-stroke0089'


class CtpCase(Dataset):
    """Prepare just one CTP case with the training-time transforms, in memory."""

    def __init__(self, subject, paired):
        paths = _case_paths(ROOT.parent / 'train' / 'derivatives', subject)
        cbv, cbf, reference = (nib.load(paths[name]) for name in ('cbv', 'cbf', 'mask'))
        _check_grid(subject, cbv, (cbf, reference))
        transform = plan_ras_orientation(cbv)['transform']
        self.reference = nib.orientations.apply_orientation(np.asanyarray(reference.dataobj), transform)
        self.maps = tuple(_read_ras(image, transform) for image in (cbv, cbf))
        common = np.ones(self.reference.shape[2], dtype=bool)
        for volume in self.maps:
            common &= (np.isfinite(volume) & (volume > 0)).any(axis=(0, 1))
        self.shared_slices = frozenset(np.flatnonzero(common))
        self.paired = paired
        if paired:
            ncct_path = ROOT.parent / 'train' / 'raw_data' / subject / 'ses-01' / f'{subject}_ses-01_ncct.nii.gz'
            ncct = nib.load(ncct_path)
            _check_grid(subject, cbv, (ncct,))
            ncct_transform = plan_ras_orientation(ncct)['transform']
            if not np.array_equal(ncct_transform, transform):
                raise ValueError(f'{subject}: NCCT and CTP orientation plans differ.')
            ct = _read_ras(ncct, ncct_transform)
            self.brain = brain_mask_from_ncct(ct)
            spacing = nib.as_closest_canonical(ncct).header.get_zooms()[:2]
            self.matrix, self.offset, _ = fit_reflection(ct, self.brain, spacing)
            if any(not (np.isfinite(m) & (m > 0) & self.brain).any() for m in self.maps):
                raise ValueError(f'{subject}: no positive signal for a map inside the brain mask.')
        else:
            volume = self.maps[0]
            positive = volume[np.isfinite(volume) & (volume > 0)]
            self.scale = float(np.percentile(positive, PERCENTILE)) if positive.size else 1.0

    def __len__(self):
        return self.reference.shape[2]

    def __getitem__(self, z):
        target = self.reference[:, :, z].T
        if self.paired:
            mask = self.brain[:, :, z]
            channels = [window_slice(volume[:, :, z], mask, name)
                        for volume, name in zip(self.maps, WINDOWS)]
            channels += [affine_transform(channel, self.matrix, self.offset, order=1, prefilter=False) * mask
                         for channel in channels]
        else:
            values = self.maps[0][:, :, z]
            positive = np.isfinite(values) & (values > 0)
            normalized = np.zeros(values.shape, dtype=np.float32)
            normalized[positive] = np.minimum(values[positive], self.scale) / self.scale
            channels = [normalized]
        parts = [letterbox_pair(channel.T, target) for channel in channels]
        geometry = parts[0][2]
        return {
            'image': torch.cat([part[0] for part in parts]), 'slice_id': z,
            **{key: torch.tensor(geometry[key]) for key in ('padding', 'source_hw', 'resized_hw')},
        }


@torch.inference_mode()
def score_case(model, dataset, reference, device, batch_size, threshold, shared_slices):
    full = ForegroundOverlapAccumulator()
    shared = ForegroundOverlapAccumulator()
    seen = 0
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        logits = model(batch['image'].to(device))
        if not torch.isfinite(logits).all():
            raise RuntimeError('The model produced non-finite logits.')
        for i, slice_id in enumerate(batch['slice_id']):
            z = int(slice_id)
            if z != seen:
                raise RuntimeError('Expected every source slice exactly once, in order.')
            restored = restore_source_grid(logits[i, 0], batch['padding'][i],
                                           batch['source_hw'][i], batch['resized_hw'][i])
            prediction = (restored.sigmoid() >= threshold).cpu().numpy()
            target = reference[:, :, z].T
            full.update(prediction, target)
            if shared_slices is not None and z in shared_slices:
                shared.update(prediction, target)
            seen += 1
    if seen != reference.shape[2]:
        raise RuntimeError('The prediction omitted source slices.')
    result = {'slices': seen, **full.compute()}
    if shared_slices is not None:
        result['common_slices'] = len(shared_slices)
        result['common_coverage'] = shared.compute() if shared_slices else None
    return result


def evaluate(key, split, subjects, split_hash, device, batch_size):
    run_name, epoch, expected_hash = RUNS[key]
    run = ROOT / 'experiments' / run_name
    checkpoint_path = run / 'best.pt'
    with checkpoint_path.open('rb') as source:
        checkpoint_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    if checkpoint_hash != expected_hash:
        raise ValueError(f'{run_name}: best.pt no longer matches the validation-selected checkpoint.')
    checkpoint = load_checkpoint(checkpoint_path)
    if (checkpoint['status'], checkpoint['epoch'], checkpoint['best_epoch']) != ('complete', epoch, epoch):
        raise ValueError(f'{run_name}: expected the locked checkpoint at epoch {epoch}.')
    expected_configs = checkpoint['source_config_hashes']
    if expected_configs['dwi_patient_split_seed42.json'] != split_hash:
        raise ValueError('The checkpoint was prepared with a different patient split.')
    check_review_dataset_records(ROOT, run, expected_configs)
    settings = checkpoint['settings']
    threshold = settings['preprocessing']['prediction_probability_threshold']
    if threshold != 0.5 or settings['spatial_preprocessing']['name'] != 'letterbox_512_v1':
        raise ValueError(f'{run_name}: expected the recorded threshold 0.50 and letterbox 512.')
    if key == 'ctp-paired':
        if settings['preprocessing']['windows'] != WINDOWS:
            raise ValueError('The paired CTP window configuration does not match the checkpoint.')
        model = MedSAM2CtpPairModel(spatial_preprocessing=settings['spatial_preprocessing'])
    else:
        model = build_model_for_settings(settings)
    model.load_state_dict(checkpoint['model_state'])
    model.eval().to(device)
    del checkpoint

    if key == 'dwi':
        dwi = dataset_for_settings(ROOT, settings, split=split, cache_size=1)
        if dwi.config != settings['preprocessing']:
            raise ValueError('DWI loader configuration differs from the checkpoint.')
    elif key == 'ctp-cbv' and settings['preprocessing']['percentile'] != PERCENTILE:
        raise ValueError('The CBV normalization percentile does not match the checkpoint.')

    rows = []
    for i, subject in enumerate(subjects, 1):
        print(f'[{key}] {split} patient {i}/{len(subjects)} ({subject})', flush=True)
        if key == 'dwi':
            case = Subset(dwi, [i for i, (case_id, _) in enumerate(dwi.slice_index) if case_id == subject])
            _, reference, _ = dwi._get_volume(subject)
            shared_slices = None
        else:
            case = CtpCase(subject, paired=key == 'ctp-paired')
            reference, shared_slices = case.reference, case.shared_slices
        result = score_case(model, case, reference, device, batch_size, threshold, shared_slices)
        rows.append({'subject': subject, **result})
        del case, reference
    report = {
        'split': split, 'split_sha256': split_hash,
        'run': run_name, 'checkpoint_epoch': epoch, 'checkpoint_sha256': checkpoint_hash,
        'prediction_probability_threshold': threshold, 'batch_size': batch_size, 'device': str(device),
        'subjects': len(rows), 'slices': sum(row['slices'] for row in rows),
        **{f'mean_patient_{metric}': mean(row[metric] for row in rows) for metric in ('dice', 'iou')},
        'patients': rows,
    }
    if key != 'dwi':
        covered = [row['common_coverage'] for row in rows if row['common_coverage'] is not None]
        report['common_coverage'] = {
            'subjects': len(covered), 'slices': sum(row['common_slices'] for row in rows),
            **{f'mean_patient_{metric}': mean(row[metric] for row in covered) if covered else None
               for metric in ('dice', 'iou')},
            'reference_voxels_outside': sum(row['true_positive'] + row['false_negative'] for row in rows)
                                        - sum(row['true_positive'] + row['false_negative'] for row in covered),
        }
    return report


def check_validation_case(key, report):
    """Compare the validation scores with the recorded artifact across devices."""
    run, epoch, _ = RUNS[key]
    path = ROOT / 'experiments' / run / f'validation_epoch{epoch:03d}.json'
    expected = next(row for row in json.loads(path.read_text())['patients'] if row['subject'] == CHECK_SUBJECT)
    actual = report['patients'][0]
    for label, scores, saved in [('full', actual, expected),
                                 ('shared', actual.get('common_coverage'), expected.get('common_coverage'))]:
        if scores is None and saved is None:
            continue
        # Accelerator differences can flip logits very close to the fixed cutoff.
        if (scores is None or saved is None
                or scores['true_positive'] + scores['false_negative'] != saved['true_positive'] + saved['false_negative']
                or any(abs(scores[metric] - saved[metric]) > 0.001 for metric in ('dice', 'iou'))):
            raise RuntimeError(f'{key}: {label} scores differ from the saved validation case.')
        print(f'{key} {label}: Dice {scores["dice"]:.6f}, IoU {scores["iou"]:.6f} '
              f'(saved {saved["dice"]:.6f}, {saved["iou"]:.6f}).', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'xpu', 'cuda', 'cpu'), default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--models', nargs='+', choices=RUNS, default=list(RUNS))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'ds5_heldout_seed42')
    parser.add_argument('--check-validation', action='store_true', help='Reproduce one validation case without scoring test data.')
    args = parser.parse_args()
    if args.batch_size < 1 or len(args.models) != len(set(args.models)):
        parser.error('Use a positive batch size and list each model once.')
    groups, split_hash = _patient_split(ROOT)
    split = 'validation' if args.check_validation else 'test'
    subjects = [CHECK_SUBJECT] if args.check_validation else groups['test']
    if len(groups['test']) != 22 or CHECK_SUBJECT not in groups['validation']:
        raise ValueError('The held-out or validation cohort differs from the report protocol.')
    paths = {key: args.output_dir / f'{key}.json' for key in args.models}
    if not args.check_validation and any(path.exists() for path in paths.values()):
        parser.error('A selected result already exists. Select the remaining models or use a new output directory.')
    torch.set_num_threads(2)
    device = select_device(args.device)
    for key in args.models:
        report = evaluate(key, split, subjects, split_hash, device, args.batch_size)
        if args.check_validation:
            check_validation_case(key, report)
            print(f'{key}: validation check passed.', flush=True)
        else:
            write_json(paths[key], report)
            print(f'{key}: Dice {report["mean_patient_dice"]:.4f}, IoU {report["mean_patient_iou"]:.4f}'
                  f' | {paths[key]}', flush=True)


if __name__ == '__main__':
    main()
