"""Simulation-pretrained frozen Diff-prior EC and ABIDE-I grouped SVM."""

import csv
import importlib.util
import json
import time
from dataclasses import asdict

import run_memoryec_mtlnet as transfer
import numpy as np
import torch
from MemoryEC.utils import normalize_per_roi
from MemoryEC.utils.classification import (
    DEFAULT_CLASSIFIER_CONFIG, METRIC_ORDER, evaluate_grouped_svm,
    grouped_stratified_cv, print_fold_summary,
)

simulation = transfer.simulation


def reference_module():
    path = simulation.ROOT.parents[2] / 'MemoryEC' / 'main_ABIDE-I.py'
    spec = importlib.util.spec_from_file_location('diffprior_abide_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_splits(labels, sites, seed):
    features = np.zeros((len(labels), 1))
    folds = []
    for fold, (train, test) in enumerate(grouped_stratified_cv(seed, 5).split(features, labels, sites), 1):
        assert not set(sites[train]) & set(sites[test])
        for inner_train, inner_test in grouped_stratified_cv(seed + fold, 3).split(
                features[train], labels[train], sites[train]):
            assert not set(sites[train][inner_train]) & set(sites[train][inner_test])
        folds.append({'fold': fold, 'train': train.tolist(), 'test': test.tolist()})
    return folds


def extract(model, subjects, reference, args, device, folder, seed):
    cache = folder / 'subject_cache'
    cache.mkdir(exist_ok=True)
    matrices, roi_labels = [], None
    inference_started = time.perf_counter()
    for index, subject in enumerate(subjects):
        with subject['path'].open() as handle:
            current = handle.readline().strip().split()[:90]
        if len(current) != 90 or (roi_labels is not None and current != roi_labels):
            raise ValueError('AAL90 ROI ordering mismatch')
        roi_labels = current
        path = cache / f"{subject['subject_id']}.npy"
        if args.resume and path.exists():
            matrix = np.load(path, allow_pickle=False)
        else:
            simulation.seed_all(seed + int(subject['subject_id']))
            bold = reference.load_bold(subject['path'])[:, :90]
            if bold.shape[1] != 90 or not np.isfinite(bold).all():
                raise ValueError(f"Invalid BOLD: {subject['path']}")
            values = normalize_per_roi(torch.from_numpy(bold)[None]).squeeze(0).numpy()
            entries = [('abide', index, values, simulation.starts(len(values)))]
            matrix = simulation.infer(model, entries, args, device)[0]
            temporary = path.with_suffix('.tmp.npy')
            np.save(temporary, matrix)
            temporary.replace(path)
        if matrix.shape != (90, 90) or not np.isfinite(matrix).all() or np.any(np.diag(matrix)):
            raise ValueError(f'Invalid cached EC: {path}')
        matrices.append(matrix)
        print(f"ABIDE {index + 1}/{len(subjects)} ID={subject['subject_id']} "
              f'elapsed={time.perf_counter() - inference_started:.1f}s', flush=True)
    return np.stack(matrices), roi_labels


def main():
    args = simulation.parse_args(abide=True)
    if args.checkpoint and len(args.seeds) != 1:
        raise ValueError('--checkpoint requires exactly one seed')
    device = torch.device(f'cuda:{args.gpu_id}' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu')
    if args.device == 'cuda' and device.type != 'cuda':
        raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    reference = reference_module()
    subjects = reference.collect_subjects(reference.ROI_DIR, reference.PHENOTYPE_PATH)
    if len(subjects) != 871:
        raise ValueError(f'Expected 871 subjects, found {len(subjects)}')
    labels = np.array([subject['label'] for subject in subjects])
    sites = np.array([subject['site'] for subject in subjects])
    for seed in args.seeds:
        splits = check_splits(labels, sites, seed)
        folder = args.output_dir / ('smoke' if args.smoke_test else 'experiment') / f'seed_{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        config = {**vars(args), 'seed': seed, 'classifier': asdict(DEFAULT_CLASSIFIER_CONFIG),
                  'subject_ids': [subject['subject_id'] for subject in subjects],
                  'labels': labels.tolist(), 'sites': sites.tolist(),
                  'protocol': 'all simulation subjects; training total loss selection; frozen ABIDE',
                  'window_size': 49, 'stride': 24, 'roi_count': 90, 'feature_count': 8010}
        config = json.loads(json.dumps(config, default=str))
        comparable = {key: value for key, value in config.items() if key not in ('resume', 'device', 'gpu_id')}
        config_path = folder / 'config.json'
        if config_path.exists():
            old = json.loads(config_path.read_text())
            old = {key: value for key, value in old.items() if key not in ('resume', 'device', 'gpu_id')}
            if not args.resume or old != comparable:
                raise ValueError('Existing run: use --resume with identical configuration or a new output directory')
        elif any(folder.iterdir()):
            raise FileExistsError(f'Unrecognized nonempty directory: {folder}')
        else:
            simulation.save_json(config_path, config)
        simulation.seed_all(seed)
        started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        best_path = folder / 'best.pt'
        checkpoint_path = args.checkpoint or (best_path if args.resume and best_path.exists() else None)
        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if checkpoint.get('selection_metric') != 'training_total_loss':
                raise ValueError('Expected all-subject training-loss-selected transfer checkpoint')
            model = simulation.make_model(simulation.argparse.Namespace(**checkpoint['args']), device)
            model.load_state_dict(checkpoint['model'])
            metadata = {'checkpoint': str(checkpoint_path), 'checkpoint_args': checkpoint['args']}
        else:
            if args.resume and any((folder / 'subject_cache').glob('*.npy')):
                raise ValueError('Subject caches require the original checkpoint; refusing mixed-model inference')
            model, temporary, metadata = transfer.pretrain(args, seed, device, folder)
            temporary.replace(best_path)
        model.eval().requires_grad_(False)
        selected = subjects[:2] if args.smoke_test else subjects
        matrices, roi_labels = extract(model, selected, reference, args, device, folder, seed)
        mask = ~np.eye(90, dtype=bool)
        features = matrices[:, mask]
        assert features.shape == (len(selected), 8010)
        np.savez_compressed(folder / 'ec_continuous.npz', ec=matrices, features=features,
                            subject_ids=[subject['subject_id'] for subject in selected],
                            labels=labels[:len(selected)], sites=sites[:len(selected)],
                            roi_names=np.array(roi_labels))
        if args.smoke_test:
            summary = {'smoke_test': True, 'classification': 'not run on two-subject smoke subset',
                       'full_cohort_split_check': 'passed', 'fold_indices': splits}
            print('Smoke passed: frozen 90x90 EC, 8010 features and full-cohort nested site splits', flush=True)
        else:
            rows, predictions = evaluate_grouped_svm(features, labels, sites, seed,
                sample_ids=[subject['subject_id'] for subject in subjects], class_names={0: 'Control', 1: 'ASD'})
            write_csv(folder / 'classification_metrics.csv', rows)
            write_csv(folder / 'subject_predictions.csv', predictions)
            print_fold_summary(seed, rows)
            statistics = [{'metric': metric, 'mean_percent': np.mean([row[metric] for row in rows]) * 100,
                           'sd_percent': np.std([row[metric] for row in rows], ddof=1) * 100}
                          for metric in METRIC_ORDER]
            write_csv(folder / 'summary.csv', statistics)
            summary = {'smoke_test': False, 'fold_indices': splits, 'statistics': statistics}
        simulation.save_json(folder / 'run.json', {**metadata, **summary, 'direction': 'EC[source,target]',
                             'roi_order': roi_labels, 'elapsed_seconds': time.perf_counter() - started,
                             'peak_cuda_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None})
        for path in (folder / 'subject_cache').glob('*.npy'):
            path.unlink()
        (folder / 'subject_cache').rmdir()
        print(f'Results: {folder}', flush=True)


if __name__ == '__main__':
    main()
