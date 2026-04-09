#!/usr/bin/env python3
"""
infer_m2t.py  —  Motion-to-Text inference without Gradio.

Usage:
  python infer_m2t.py outputs/markers_output_script_1_motiongpt3.npy
  python infer_m2t.py outputs/markers_output_script_1_motiongpt3.npy --prompt "Describe this motion."

Must be run from C:\\MotionGPT3 with the motiongpt3 conda environment active.
"""

import sys, os, argparse, time
import numpy as np
import torch
import pytorch_lightning as pl
import moviepy.editor as mp

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from motGPT.config import parse_args
from motGPT.data.build_data import build_data
from motGPT.models.build_model import build_model
import motGPT.render.matplot.plot_3d_global as plot_3d


def motion_feats_to_tokens(motion_feat, vae, length):
    dist = vae.encode_dist(motion_feat, [length])
    z, _ = vae.encode_dist2z(dist)
    return z.permute(1, 0, 2).mul_(vae.mean_std_inv)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('npy', help='NPY file (T, 263) from convert_mocap.py')
    p.add_argument('--prompt', default='Describe the motion represented by <Motion_Placeholder> in plain English.',
                   help='Instruction prompt (must contain <Motion_Placeholder>)')
    # Parse our args first, then strip them so motGPT's parse_args sees only the script name
    args, remaining = p.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    if '<Motion_Placeholder>' not in args.prompt:
        args.prompt = args.prompt.rstrip() + ' <Motion_Placeholder>'

    # ── Load model (same initialisation as app.py) ──────────────────────────
    print('Loading model...')
    cfg = parse_args(phase='webui')
    cfg.FOLDER = 'cache'
    os.makedirs(cfg.FOLDER, exist_ok=True)
    pl.seed_everything(cfg.SEED_VALUE)

    device = torch.device('cuda' if cfg.ACCELERATOR == 'gpu' else 'cpu')
    datamodule = build_data(cfg, phase='test')
    model = build_model(cfg, datamodule).eval()
    state_dict = torch.load(cfg.TEST.CHECKPOINTS, map_location='cpu')['state_dict']
    model.load_state_dict(state_dict)
    model.to(device)
    print(f'Model loaded on {device}')

    # ── Load motion features ─────────────────────────────────────────────────
    print(f'Loading: {args.npy}')
    feats_np = np.load(args.npy).astype(np.float32)   # (T, 263)
    feats = torch.tensor(feats_np, device=device)      # (T, 263)
    if feats.dim() == 2:
        feats = feats.unsqueeze(0)                     # (1, T, 263)

    motion_length = feats.shape[1]
    print(f'  Frames: {motion_length}  ({motion_length / 20.0:.1f}s at 20 Hz)')

    # ── Normalise and tokenise ───────────────────────────────────────────────
    motion_feat = datamodule.normalize(feats)          # (1, T, 263)
    motion_tokens = motion_feats_to_tokens(motion_feat, model.vae, motion_length)

    # ── Build prompt ─────────────────────────────────────────────────────────
    prompt = model.lm.placeholder_fulfill(
        args.prompt, motion_length, model.lm.input_motion_holder_seq, '')
    print(f'Prompt: {args.prompt}')

    batch = {
        'length':              [motion_length],
        'text':                [prompt],
        'motion_tokens_input': [motion_tokens],
        'feats_ref':           feats,
    }

    # ── Inference ────────────────────────────────────────────────────────────
    print('Running M2T inference...')
    with torch.no_grad():
        outputs = model(batch, task='m2t')

    text = outputs['texts'][0]
    print(f'\n=== Motion-to-Text output ===\n{text}\n')

    # ── Skeleton visualisation (fast mode, same as Gradio app) ───────────────
    print('Rendering skeleton visualisation...')
    # feats2joints expects normalised features (it denormalises internally before recover_from_ric)
    joints = datamodule.feats2joints(motion_feat.cpu()).cpu().numpy()  # (1, T, 22, 3)

    stem = os.path.splitext(os.path.basename(args.npy))[0]
    gif_path = os.path.join('cache', f'{stem}.gif')
    mp4_path = os.path.join('cache', f'{stem}.mp4')
    os.makedirs('cache', exist_ok=True)

    plot_3d.draw_to_batch(joints, [text], [gif_path])
    clip = mp.VideoFileClip(gif_path)
    clip.write_videofile(mp4_path, logger=None)
    clip.close()

    print(f'Saved → {mp4_path}')
    # Open with the default Windows video player
    os.startfile(os.path.abspath(mp4_path))


if __name__ == '__main__':
    main()
