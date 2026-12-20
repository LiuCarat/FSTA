"""Shared-node-count MPM + Diff-prior on MemoryEC simulation folds."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import itertools
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
sys.path.insert(0, str(ROOT / 'MPM_with_diffusion'))

import numpy as np
import torch
from models.encoder import RNNENC
from models.decoder import RNNDEC
from models.nri import NRIModel
from models.gnn import GNN
from diffusion_prior2 import DiffusionPrior
from utils.metric import nll_gaussian

from MemoryEC.data.simulation.loader import PROCESSED_DIR, base_network
from MemoryEC.main_Sim import fold_split
from MemoryEC.utils import directed_metrics


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path, values):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(values, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def starts(length, window=49, stride=24):
    if length < window:
        raise ValueError(f'Sequence length {length} < window size {window}; no padding allowed')
    indices = list(range(0, length - window + 1, stride))
    if indices[-1] != length - window:
        indices.append(length - window)
    return indices


def graph(model, nodes, device):
    model.size = nodes
    model.es = torch.tensor(list(itertools.permutations(range(nodes), 2)),
                            device=device, dtype=torch.long).T.contiguous()


def make_model(args, device):
    encoder = RNNENC(1, args.hidden_dim, 2, 0., reducer='cnn')
    decoder = RNNDEC(1, 2, args.hidden_dim, args.hidden_dim, args.hidden_dim,
                     0., skip_first=True)
    prior = DiffusionPrior(latent_dim=2, timesteps=args.diffusion_steps,
                           schedule='linear', time_emb_dim=64, hidden_dim=128,
                           dropout=.3, variance_type='beta', train_t_max=60,
                           train_num_t=2)
    model = NRIModel(encoder, decoder, np.array([[0, 1], [1, 0]]), 2,
                     diff_prior=prior, use_diff_prior=True, diff_t_ref=30,
                     diff_refine_gamma=.1, diff_refine_noise='fixed',
                     diff_refine_noise_seed=0, diff_refine_clip=10.)
    return model.to(device)


def load_subjects(scenes, data_dir):
    subjects = []
    for scene in scenes:
        with np.load(data_dir / f'{scene}.npz', allow_pickle=False) as data:
            bold = np.asarray(data['bold'], dtype=np.float32)
        if bold.ndim != 3 or not np.isfinite(bold).all():
            raise ValueError(f'Invalid BOLD in {scene}')
        for subject, sequence in enumerate(bold):
            deviation = sequence.std(axis=0, keepdims=True)
            sequence = (sequence - sequence.mean(axis=0, keepdims=True)) / np.where(
                deviation > 0, deviation, 1.)
            subjects.append((scene, subject, sequence, starts(len(sequence))))
    return subjects


def batches(subjects, batch_size, rng=None):
    grouped = defaultdict(list)
    for subject_index, (_, _, sequence, windows) in enumerate(subjects):
        chosen = [int(rng.choice(windows))] if rng is not None else windows
        for offset in chosen:
            grouped[sequence.shape[1]].append((subject_index, offset))
    groups = []
    for entries in grouped.values():
        if rng is not None:
            rng.shuffle(entries)
        groups.extend(entries[index:index + batch_size]
                      for index in range(0, len(entries), batch_size))
    if rng is not None:
        rng.shuffle(groups)
    for entries in groups:
        array = np.stack([subjects[index][2][offset:offset + 49]
                          for index, offset in entries])[..., None]
        yield entries, torch.from_numpy(array)


def objective(model, states, args, hard=False):
    output, _, logits = model(states, states, p=True, hard=hard, M=args.prediction_steps,
                              tosym=False, return_logits_for_diff=True)
    diffusion = model.diff_prior.loss(logits, t_max=60, num_t_samples=2)
    if isinstance(diffusion, tuple):
        diffusion = diffusion[0]
    return nll_gaussian(output, states[:, 1:], args.variance) + args.lambda_diff * diffusion


def validation(model, subjects, args, device):
    model.eval()
    losses = np.zeros(len(subjects), dtype=np.float64)
    counts = np.zeros(len(subjects), dtype=np.int64)
    with torch.no_grad():
        for entries, states in batches(subjects, args.batch_size):
            states = states.to(device)
            graph(model, states.shape[2], device)
            loss = float(objective(model, states, args, hard=True))
            for index, _ in entries:
                losses[index] += loss
                counts[index] += 1
    return float(np.mean(losses / counts))


def matrix_from_edges(model, probabilities):
    matrices = np.zeros((probabilities.shape[1], model.size, model.size), dtype=np.float32)
    target, source = model.es.cpu().numpy()
    matrices[:, source, target] = probabilities[..., 1].T
    return matrices


def infer(model, subjects, args, device):
    model.eval()
    totals = [np.zeros((entry[2].shape[1],) * 2, dtype=np.float64) for entry in subjects]
    counts = np.zeros(len(subjects), dtype=np.int64)
    with torch.inference_mode():
        for entries, states in batches(subjects, args.inference_batch_size):
            graph(model, states.shape[2], device)
            probabilities = model.predict_relations(states.to(device), tosym=False).cpu().numpy()
            for (index, _), matrix in zip(entries, matrix_from_edges(model, probabilities)):
                totals[index] += matrix
                counts[index] += 1
    return [matrix / count for matrix, count in zip(totals, counts)]


def family_splits(args):
    families = {index: [] for index in range(1, 10)}
    for path in sorted(args.data_dir.glob('Network*.npz')):
        families[base_network(path.stem)].append(path.stem)
    if sum(map(len, families.values())) != 18 or not all(families.values()):
        raise ValueError('Expected exactly 18 scenes across all nine families')
    result = {}
    for fold in range(1, 10):
        split = fold_split(fold, families)
        family_sets = [{base_network(scene) for scene in split[part]}
                       for part in ('train', 'val', 'test')]
        assert list(map(len, family_sets)) == [6, 2, 1]
        assert not any(left & right for left, right in itertools.combinations(family_sets, 2))
        result[fold] = split
    return result


def run_fold(seed, fold, split, args, device, seed_dir):
    folder = seed_dir / f'fold_{fold:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'run.json').exists() or (folder / 'ec_continuous.npz').exists():
        raise FileExistsError(f'Existing results: {folder}; choose a new --output-dir')
    seed_all(seed)
    rng = np.random.default_rng(seed)
    train = load_subjects(split['train'], args.data_dir)
    val = load_subjects(split['val'], args.data_dir)
    model = make_model(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=.5)
    best_loss, best_epoch = float('inf'), 0
    checkpoint = folder / 'best.tmp.pt'
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, samples = 0., 0
        for entries, states in batches(train, args.batch_size, rng):
            states = states.to(device)
            graph(model, states.shape[2], device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, states, args)
            (loss * args.loss_scale).backward()
            optimizer.step()
            total += float(loss.detach()) * len(entries)
            samples += len(entries)
        scheduler.step()
        val_loss = validation(model, val, args, device)
        if not np.isfinite(val_loss):
            raise FloatingPointError(f'Nonfinite validation loss at epoch {epoch}')
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save({'model': model.state_dict(), 'args': vars(args),
                        'epoch': epoch, 'validation_loss': val_loss}, checkpoint)
        if epoch == 1 or epoch % args.log_every == 0:
            print(f'seed={seed} fold={fold} epoch={epoch} train={total / samples:.6g} '
                  f'val={val_loss:.6g} best={best_epoch} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        if args.patience and epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)['model'])
    arrays, rows, scene_info = {}, [], {}
    for part in ('val', 'test'):
        subjects = val if part == 'val' else load_subjects(split[part], args.data_dir)
        matrices = infer(model, subjects, args, device)
        for scene in split[part]:
            group = np.stack([matrix for entry, matrix in zip(subjects, matrices) if entry[0] == scene])
            aggregate = group.mean(axis=0)
            arrays[f'{part}__{scene}'] = aggregate
            if args.save_subjects:
                arrays[f'{part}__{scene}__subjects'] = group
            with np.load(args.data_dir / f'{scene}.npz', allow_pickle=False) as data:
                target = (data['adj'] != 0).astype(np.uint8)
            metric = directed_metrics(target, aggregate)
            row = {'seed': seed, 'fold': fold, 'split': part, 'scene': scene,
                   'nodes': aggregate.shape[0], 'subjects': len(group),
                   'auroc': metric['auroc'], 'auprc': metric['auprc']}
            rows.append(row)
            scene_info[f'{part}__{scene}'] = row
            print(f"{part} {scene}: AUROC={row['auroc']:.6f} AUPRC={row['auprc']:.6f}", flush=True)
    temporary = folder / 'ec_continuous.tmp.npz'
    np.savez_compressed(temporary, **arrays)
    temporary.replace(folder / 'ec_continuous.npz')
    save_json(folder / 'run.json', {'seed': seed, 'fold': fold, 'split': split,
              'parameters': vars(args), 'best_epoch': best_epoch, 'validation_loss': best_loss,
              'validation_objective': 'subject-balanced mean NLL + lambda_diff * DDPM loss',
              'scenes': scene_info, 'elapsed_seconds': time.perf_counter() - started,
              'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
              'peak_cuda_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
              'direction': 'EC[source,target]', 'positive_class': 1,
              'window_aggregation': 'window mean per subject, then subject mean per scene'})
    if args.save_checkpoint:
        checkpoint.replace(folder / 'best.pt')
    else:
        checkpoint.unlink()
    return rows


def smoke(args, device):
    seed_all(42)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = make_model(args, device)
    parameter_ids = [id(parameter) for parameter in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    report = {'device': str(device), 'config': vars(args), 'tests': []}
    for nodes in (3, 5):
        started = time.perf_counter()
        model.train()
        graph(model, nodes, device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, torch.randn(2, 49, nodes, 1, device=device), args)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
        optimizer.step()
        assert parameter_ids == [id(parameter) for parameter in model.parameters()]
        report['tests'].append({'test': 'shared_backward', 'nodes': nodes,
                                'loss': float(loss.detach()), 'seconds': time.perf_counter()-started})
        print(f'smoke shared forward/backward N={nodes}: passed', flush=True)
    graph(model, 3, device)
    edge = next(index for index in range(model.es.shape[1])
                if model.es[:, index].tolist() == [2, 0])
    messages = torch.zeros(model.es.shape[1], 1, device=device)
    messages[edge] = 1
    _, receivers, size = GNN().message(torch.zeros(3, 1, device=device), model.es)
    received = GNN().aggregate(messages, receivers, size, agg='add')
    assert received[:, 0].tolist() == [0., 0., 1.]
    probabilities = np.zeros((6, 1, 2), np.float32)
    probabilities[edge, 0, 1] = .73
    assert matrix_from_edges(model, probabilities)[0, 0, 2] == np.float32(.73)
    report['edge_direction'] = 'passed: es[target,source] -> matrix[source,target]'
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    reloaded = make_model(args, device)
    reloaded.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
    model.eval()
    reloaded.eval()
    states = torch.randn(1, 49, 3, 1, device=device)
    graph(reloaded, 3, device)
    seed_all(1234)
    with torch.inference_mode():
        expected = model.predict_relations(states)
        seed_all(1234)
        actual = reloaded.predict_relations(states)
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    report['checkpoint_reload'] = 'passed (exact equality with identical RNG state)'
    print('smoke directed mapping and checkpoint reload: passed', flush=True)
    reloaded.requires_grad_(False)
    for nodes in (7, 90):
        print(f'smoke frozen inference N={nodes}: starting', flush=True)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        graph(reloaded, nodes, device)
        with torch.inference_mode():
            probability = reloaded.predict_relations(torch.randn(1, 49, nodes, 1, device=device))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        assert probability.shape == (nodes * (nodes - 1), 1, 2)
        assert torch.isfinite(probability).all()
        report['tests'].append({'test': 'frozen_inference', 'nodes': nodes,
                                'seconds': time.perf_counter()-started,
                                'peak_cuda_bytes': torch.cuda.max_memory_allocated(device)
                                if device.type == 'cuda' else None})
    splits = family_splits(args)
    report['splits'] = splits
    scene = splits[1]['train'][0]
    subjects = load_subjects([scene], args.data_dir)
    assert all(set(range(len(entry[2]))) == set(itertools.chain.from_iterable(
        range(offset, offset+49) for offset in entry[3])) for entry in subjects)
    seen = [index for entries, _ in batches(subjects, args.batch_size, np.random.default_rng(42))
            for index, _ in entries]
    assert sorted(seen) == list(range(len(subjects)))
    report['window_sampling'] = 'passed: complete coverage; one window per subject per epoch'
    report['parameter_count'] = sum(parameter.numel() for parameter in model.parameters())
    save_json(args.output_dir / 'smoke_report.json', report)
    print(json.dumps(report, indent=2, default=str), flush=True)


def parse_args(mtlnet=False, abide=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 1234, 2024])
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 10), default=list(range(1, 10)))
    parser.add_argument('--data-dir', type=Path, default=PROCESSED_DIR)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'simulation')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--inference-batch-size', type=int, default=1)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--diffusion-steps', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=2.5e-4)
    parser.add_argument('--lambda-diff', type=float, default=100.)
    parser.add_argument('--variance', type=float, default=5e-5)
    parser.add_argument('--loss-scale', type=float, default=1e-5)
    parser.add_argument('--prediction-steps', type=int, default=10)
    parser.add_argument('--patience', type=int, default=0, help='0 disables early stopping')
    parser.add_argument('--log-every', type=int, default=1)
    parser.add_argument('--save-subjects', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--save-checkpoint', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    if mtlnet or abide:
        parser.set_defaults(output_dir=ROOT / 'outputs' / 'mtlnet_all_subjects', seeds=[42])
        parser.add_argument('--checkpoint', type=Path)
    if abide:
        parser.set_defaults(output_dir=ROOT / 'outputs' / 'abide_i')
        parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if (mtlnet or abide) and args.patience != 0:
        parser.error('MTLnet pretraining disables early stopping; use --patience 0')
    if min(args.epochs, args.batch_size, args.inference_batch_size, args.log_every) < 1:
        parser.error('epochs/batch sizes/log interval must be positive')
    if args.diffusion_steps <= 30 or args.patience < 0:
        parser.error('diffusion steps must exceed fixed refinement t=30; patience >= 0')
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.is_relative_to(ROOT):
        parser.error('Outputs must stay under the Diffprior directory')
    return args


def main():
    args = parse_args()
    device = torch.device(f'cuda:{args.gpu_id}' if args.device != 'cpu' and torch.cuda.is_available()
                          else 'cpu')
    if args.device == 'cuda' and device.type != 'cuda':
        raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if args.smoke_test:
        smoke(args, device)
        return
    splits = family_splits(args)
    for seed in args.seeds:
        seed_dir = args.output_dir / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        if (seed_dir / 'config.json').exists():
            raise FileExistsError(f'Existing seed configuration: {seed_dir}; use another output directory')
        save_json(seed_dir / 'config.json', {**vars(args), 'encoder': 'RNNENC', 'decoder': 'RNNDEC',
                  'sym': False, 'reg': 0., 'skip_first': True, 'edge_types': 2,
                  'window_size': 49, 'stride': 24, 'device_resolved': str(device),
                  'official_commit': 'ce971df32b7ba277921c6784ce45c5f87a217978'})
        rows = []
        for fold in args.folds:
            rows.extend(run_fold(seed, fold, splits[fold], args, device, seed_dir))
            with (seed_dir / 'all_scene_metrics.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    main()
