"""Unsupervised simulation pretraining and frozen MTLnet transfer."""

import csv
import time
import run_memoryec_simulation as simulation
import numpy as np
import torch
from MemoryEC.data.real.loader import load_mtlnet
from MemoryEC.utils import directed_metrics, normalize_per_roi
from MemoryEC.pretrain import all_simulation_scenes


def training_subjects(args):
    scenes = all_simulation_scenes()
    if len(scenes) != 18 or len(set(scenes)) != 18:
        raise ValueError('Expected 18 distinct simulation scenes')
    train, counts = [], {}
    for scene in scenes:
        with np.load(args.data_dir / f'{scene}.npz', allow_pickle=False) as data:
            bold = np.asarray(data['bold'], dtype=np.float32)
        if bold.ndim != 3 or not np.isfinite(bold).all():
            raise ValueError(f'Invalid BOLD: {scene}')
        normalized = normalize_per_roi(torch.from_numpy(bold)).numpy()
        counts[scene] = len(normalized)
        train.extend((scene, index, values, simulation.starts(len(values)))
                     for index, values in enumerate(normalized))
    if args.smoke_test:
        nodes = sorted({entry[2].shape[1] for entry in train})[:2]
        train = [next(entry for entry in train if entry[2].shape[1] == size) for size in nodes]
        train = [(scene, subject, values[:49], [0]) for scene, subject, values, _ in train]
    return train, counts


def pretrain(args, seed, device, folder):
    train, counts = training_subjects(args)
    model = simulation.make_model(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 200, .5)
    rng = np.random.default_rng(seed)
    best, best_epoch = float('inf'), 0
    path = folder / 'best.tmp.pt'
    for epoch in range(1, (1 if args.smoke_test else args.epochs) + 1):
        model.train()
        total, samples, seen = 0., 0, []
        for entries, states in simulation.batches(train, args.batch_size, rng):
            states = states.to(device)
            simulation.graph(model, states.shape[2], device)
            optimizer.zero_grad(set_to_none=True)
            loss = simulation.objective(model, states, args)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            (loss * args.loss_scale).backward()
            optimizer.step()
            total += float(loss.detach()) * len(entries)
            samples += len(entries)
            seen.extend(index for index, _ in entries)
        assert sorted(seen) == list(range(len(train)))
        score = total / samples
        if not np.isfinite(score):
            raise FloatingPointError('Nonfinite epoch training loss')
        if score < best:
            best, best_epoch = score, epoch
            torch.save({'model': model.state_dict(), 'args': vars(args), 'epoch': epoch,
                        'training_loss': score, 'selection_metric': 'training_total_loss'}, path)
        scheduler.step()
        if epoch == 1 or epoch % args.log_every == 0:
            print(f'seed={seed} epoch={epoch} train_total={score:.6g} best={best_epoch}', flush=True)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)['model'])
    return model, path, {'scene_subject_counts': counts, 'best_epoch': best_epoch,
                         'training_loss': best, 'train_count': len(train), 'val_count': 0,
                         'selection_metric': 'subject-weighted complete-epoch mean NLL + lambda_diff * diffusion',
                         'early_stopping': False}


def main():
    args = simulation.parse_args(mtlnet=True)
    if args.checkpoint and len(args.seeds) != 1:
        raise ValueError('--checkpoint requires one explicit --seeds value')
    device = torch.device(f'cuda:{args.gpu_id}' if args.device != 'cpu' and torch.cuda.is_available()
                          else 'cpu')
    if args.device == 'cuda' and device.type != 'cuda':
        raise RuntimeError('CUDA unavailable')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    output = args.output_dir / 'smoke' if args.smoke_test else args.output_dir
    for seed in args.seeds:
        folder = output / f'seed_{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError(f'Refusing to overwrite {folder}')
        simulation.seed_all(seed)
        simulation.save_json(folder / 'config.json', {**vars(args), 'seed': seed,
                             'protocol': 'simulation pretrain; frozen MTLnet',
                             'training_subjects': 'all subjects from all 18 scenes',
                             'selection_metric': 'training_total_loss', 'standardization_eps': 1e-6,
                             'window_size': 49, 'stride': 24, 'sym': False,
                             'reg': 0, 'skip_first': True, 'positive_class': 1})
        started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        temporary = None
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
            model = simulation.make_model(simulation.argparse.Namespace(**checkpoint['args']), device)
            model.load_state_dict(checkpoint['model'])
            metadata = {'checkpoint': str(args.checkpoint.resolve()),
                        'checkpoint_args': checkpoint['args']}
        else:
            model, temporary, metadata = pretrain(args, seed, device, folder)
        model.eval().requires_grad_(False)
        arrays, rows, roi_orders = {}, [], {}
        for side in ('left', 'right'):
            data = load_mtlnet(side)
            subjects = []
            for index, (values, length) in enumerate(zip(data['bold'], data['lengths'])):
                length = int(length)
                if not 49 <= length <= len(values):
                    raise ValueError(f'Invalid subject length: {side}/{index}')
                values = np.asarray(values[:length], dtype=np.float32)
                if values.shape[1] != 7 or not np.isfinite(values).all():
                    raise ValueError('Expected finite seven-ROI BOLD')
                values = normalize_per_roi(torch.from_numpy(values)[None]).squeeze(0).numpy()
                subjects.append((side, index, values, simulation.starts(length)))
            if args.smoke_test:
                subjects = subjects[:2]
            matrices = np.stack(simulation.infer(model, subjects, args, device))
            aggregate = matrices.mean(axis=0)
            assert matrices.shape == (len(subjects), 7, 7)
            assert np.isfinite(matrices).all() and np.all(np.diag(aggregate) == 0)
            arrays[side] = aggregate
            arrays[f'{side}__subjects'] = matrices
            arrays[f'{side}__subject_ids'] = data['subject_ids'][:len(subjects)]
            arrays[f'{side}__roi_names'] = data['roi_names']
            roi_orders[side] = [str(name) for name in data['roi_names']]
            np.save(folder / f'{side}_ec_continuous.npy', aggregate)
            metrics = directed_metrics((data['adj'] != 0).astype(np.uint8), aggregate)
            rows.append({'seed': seed, 'side': side, 'subjects': len(subjects),
                         'auroc': metrics['auroc'], 'auprc': metrics['auprc']})
            print(f"{side}: subjects={len(subjects)} AUROC={metrics['auroc']:.6f} "
                  f"AUPRC={metrics['auprc']:.6f}", flush=True)
        np.savez_compressed(folder / 'ec_continuous.npz', **arrays)
        with (folder / 'scene_metrics.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        simulation.save_json(folder / 'run.json', {**metadata, 'seed': seed,
                             'roi_order': roi_orders, 'direction': 'EC[source,target]',
                             'aggregation': 'window mean then subject mean',
                             'smoke_test': args.smoke_test, 'seconds': time.perf_counter() - started,
                             'peak_cuda_bytes': torch.cuda.max_memory_allocated(device)
                             if device.type == 'cuda' else None})
        if temporary:
            if args.save_checkpoint:
                temporary.replace(folder / 'best.pt')
            else:
                temporary.unlink()


if __name__ == '__main__':
    main()
