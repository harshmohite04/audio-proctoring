#!/usr/bin/env python3
"""
param_sweep.py  -  Fast parameter sweep for audio proctoring system.

Speed optimisations vs v1:
  1. Window embeddings extracted ONCE per (audio, noise, window_config) — baseline
     is NOT part of Phase 1.  Halves GPU inference runs: 380 instead of 760.
  2. Batched GPU inference  — all windows in one model call (batch_size=32).
  3. Parallel CPU feature extraction via ThreadPoolExecutor.
  4. Vectorised Phase 2 — numpy dot-product for confidence; GT labels pre-computed.
  5. Real-time progress table written to sweep_results/progress.log after every run.

Usage:
  python param_sweep.py               # full sweep
  python param_sweep.py --quick       # tiny grid, ~minutes
  python param_sweep.py --phase1-only
  python param_sweep.py --phase2-only # needs phase1_cache.pkl
  python param_sweep.py --batch-size 64 --workers 8
"""

import sys, os, json, pickle, argparse, time, itertools, csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import noisereduce as nr
import librosa
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
from audio_processing import AudioProctor, _compare_features, _extract_voice_features, SR

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & FILE MAP
# ─────────────────────────────────────────────────────────────────────────────

SPLIT_DIR   = Path(__file__).parent
BACKEND_DIR = SPLIT_DIR.parent / "backend"

AUDIO_JSON_MAP = {
    "1040_call_a29eaef4c4f98b4b5a12ebbbea5.wav": "1040.json",
    "1041_call_97f99d402cee35f4f427d8b462a.wav": "1041.json",
    "1042_call_a045edceeca026c574b7bcfa3fa.wav": "agent_9374460fd997887e966c74b8d5_call_a045edceeca026c574b7bcfa3fa_2_voice.json",
    "1043_call_9fc4b537af45fc88f9ab1100658.wav": "1043.json",
}
BASELINE_FILES = ["Neil Baseline 30sec.mp3", "Neil Baseline.mp3"]
FEATURE_NAMES  = ["embedding", "mfcc", "pitch", "speaking_rate", "spectral", "energy"]

# ─────────────────────────────────────────────────────────────────────────────
# PARAMETER GRIDS
# ─────────────────────────────────────────────────────────────────────────────

WINDOW_PAIRS = [
    (1.0, 0.5), (1.0, 1.0),
    (1.5, 0.5), (1.5, 1.0), (1.5, 1.5),
    (2.0, 0.5), (2.0, 1.0), (2.0, 1.5), (2.0, 2.0),
    (3.0, 0.5), (3.0, 1.0), (3.0, 1.5), (3.0, 2.0), (3.0, 3.0),
    (5.0, 0.5), (5.0, 1.0), (5.0, 1.5), (5.0, 2.0), (5.0, 3.0),
]

NOISE_PRESETS = {
    "none":       {"skip": True},
    "light":      {"skip": False, "stationary": False, "prop_decrease": 0.50},
    "current":    {"skip": False, "stationary": False, "prop_decrease": 0.75},
    "aggressive": {"skip": False, "stationary": False, "prop_decrease": 0.95},
    "stationary": {"skip": False, "stationary": True,  "prop_decrease": 0.75},
}

WEIGHT_PRESETS = {
    "current":            {"embedding": 0.40, "mfcc": 0.20, "pitch": 0.15, "speaking_rate": 0.10, "spectral": 0.08, "energy": 0.07},
    "embedding_heavy":    {"embedding": 0.60, "mfcc": 0.15, "pitch": 0.10, "speaking_rate": 0.05, "spectral": 0.05, "energy": 0.05},
    "embedding_dominant": {"embedding": 0.75, "mfcc": 0.10, "pitch": 0.05, "speaking_rate": 0.04, "spectral": 0.03, "energy": 0.03},
    "balanced":           {"embedding": 0.30, "mfcc": 0.20, "pitch": 0.20, "speaking_rate": 0.10, "spectral": 0.10, "energy": 0.10},
    "mfcc_heavy":         {"embedding": 0.30, "mfcc": 0.35, "pitch": 0.15, "speaking_rate": 0.08, "spectral": 0.06, "energy": 0.06},
    "pitch_boosted":      {"embedding": 0.35, "mfcc": 0.15, "pitch": 0.25, "speaking_rate": 0.10, "spectral": 0.08, "energy": 0.07},
    "no_pitch_rate":      {"embedding": 0.50, "mfcc": 0.25, "pitch": 0.00, "speaking_rate": 0.00, "spectral": 0.15, "energy": 0.10},
    "embedding_only":     {"embedding": 1.00, "mfcc": 0.00, "pitch": 0.00, "speaking_rate": 0.00, "spectral": 0.00, "energy": 0.00},
}

PHASE2_PARAMS = {
    "confidence_threshold":       [20, 25, 30, 35, 40, 45, 50, 60],
    "rms_silence_threshold":      [0.005, 0.01, 0.0125, 0.0150, 0.0175],
    "min_flagged_duration":       [1.0, 2.0, 3.0, 5.0],
    "cluster_distance_threshold": [0.5, 0.65, 0.8, 1.0],
}

# Quick mode
WINDOW_PAIRS_QUICK   = [(1.0, 1.0), (2.0, 2.0), (3.0, 1.5)]
NOISE_PRESETS_QUICK  = {k: NOISE_PRESETS[k] for k in ["none", "current"]}
BASELINE_FILES_QUICK = ["Neil Baseline 30sec.mp3"]
PHASE2_PARAMS_QUICK  = {
    "confidence_threshold":       [30, 40, 50],
    "rms_silence_threshold":      [0.0125, 0.0150],
    "min_flagged_duration":       [2.0, 3.0],
    "cluster_distance_threshold": [0.8],
}

MIN_OVERLAP = 0.3   # seconds of overlap needed to label a window

# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RawWindow:
    start: float
    end:   float
    rms:   float
    embedding: np.ndarray   # (D,)
    features:  dict         # raw acoustic features (NOT similarities)


@dataclass
class WindowCache:
    """All windows for one (audio_file, noise_preset, window_sec, window_step) combo."""
    audio_file:   str
    noise_preset: str
    window_sec:   float
    window_step:  float
    windows:      list          # list[RawWindow]
    ground_truth: list          # list[(start, end, role)]
    gt_labels:    np.ndarray    # (N,) pre-labelled: 0=silence, 1=user, 2=agent


@dataclass
class BaselineProfile:
    baseline_file: str
    noise_preset:  str
    embedding:     np.ndarray
    features:      dict

# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH
# ─────────────────────────────────────────────────────────────────────────────

def load_ground_truth(json_path: Path) -> list:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    result = []
    for seg in data["call"]["transcript_object"]:
        role  = seg.get("role")
        words = seg.get("words")
        if not words or role not in ("user", "agent"):
            continue
        s, e = float(words[0]["start"]), float(words[-1]["end"])
        if e > s:
            result.append((s, e, role))
    return result


def label_windows_bulk(windows: list, gt: list) -> np.ndarray:
    """Pre-label every window. 0=silence, 1=user, 2=agent."""
    labels = np.zeros(len(windows), dtype=np.int8)
    for i, w in enumerate(windows):
        u_ov = a_ov = 0.0
        for s, e, role in gt:
            ov = max(0.0, min(w.end, e) - max(w.start, s))
            if role == "user":  u_ov += ov
            else:               a_ov += ov
        if (u_ov + a_ov) < MIN_OVERLAP:
            labels[i] = 0
        elif u_ov >= a_ov:
            labels[i] = 1   # user
        else:
            labels[i] = 2   # agent
    return labels

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_and_denoise(path: Path, cfg: dict) -> np.ndarray:
    audio, _ = librosa.load(str(path), sr=SR, mono=True)
    if not cfg.get("skip", False):
        audio = nr.reduce_noise(y=audio, sr=SR,
                                stationary=cfg["stationary"],
                                prop_decrease=cfg["prop_decrease"])
    return audio.astype(np.float32)


def merge_windows(times: list, gap: float = 1.0) -> list:
    if not times:
        return []
    s_times = sorted(times, key=lambda x: x[0])
    merged  = [list(s_times[0])]
    for s, e in s_times[1:]:
        if s <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]

# ─────────────────────────────────────────────────────────────────────────────
# PROGRESS LOG
# ─────────────────────────────────────────────────────────────────────────────

LOG_HEADER_P1 = (
    "Timestamp            | Phase  | Run    | Total | AudioFile              "
    "| Noise      | WinSec | WinStep | Windows | Time_s | ETA_min\n"
    + "-"*115 + "\n"
)

LOG_HEADER_P2 = (
    "Timestamp            | Phase  | Run    | Total | AudioFile              "
    "| Noise      | WinSec | WinStep | Baseline       | Evals   | Time_s | BestMF1\n"
    + "-"*130 + "\n"
)


def log_p1(log_path: Path, run_idx: int, total: int, cache: WindowCache,
           n_win: int, elapsed: float, eta_min: float):
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = (f"{ts} | PHASE1 | {run_idx:6d} | {total:5d} | "
           f"{cache.audio_file[:22]:<22} | {cache.noise_preset:<10} | "
           f"{cache.window_sec:6.1f} | {cache.window_step:7.1f} | "
           f"{n_win:7d} | {elapsed:6.1f} | {eta_min:7.1f}\n")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(row)


def log_p2(log_path: Path, run_idx: int, total: int, cache: WindowCache,
           bf: str, n_evals: int, elapsed: float, best_mf1: float):
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = (f"{ts} | PHASE2 | {run_idx:6d} | {total:5d} | "
           f"{cache.audio_file[:22]:<22} | {cache.noise_preset:<10} | "
           f"{cache.window_sec:6.1f} | {cache.window_step:7.1f} | "
           f"{bf[:14]:<14} | {n_evals:7d} | {elapsed:6.1f} | {best_mf1:.4f}\n")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(row)

# ─────────────────────────────────────────────────────────────────────────────
# BATCHED GPU EMBEDDING EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_embeddings_batched(proctor: AudioProctor,
                                chunks: list,
                                batch_size: int = 32) -> list:
    """Run the speaker embedding model on a list of numpy chunks in batches."""
    embeddings = []
    for i in range(0, len(chunks), batch_size):
        batch  = chunks[i : i + batch_size]
        max_t  = max(len(c) for c in batch)
        tensors = []
        for c in batch:
            t = torch.tensor(c, dtype=torch.float32)
            if len(c) < max_t:
                t = F.pad(t, (0, max_t - len(c)))
            tensors.append(t)
        # (B, 1, T)
        batch_t = torch.stack(tensors).unsqueeze(1).to(proctor.device)
        with torch.no_grad():
            try:
                out = proctor.embedding_model({"waveform": batch_t, "sample_rate": SR})
                if isinstance(out, torch.Tensor):
                    embs = out.cpu().numpy()
                else:
                    embs = np.array(out)
                    if embs.ndim == 1:
                        embs = embs.reshape(1, -1)
            except Exception:
                # Fallback: sequential via Inference wrapper
                embs = np.stack([
                    np.array(proctor.inference(proctor._waveform_dict(c)))
                    for c in batch
                ])
        embeddings.extend(embs)
    return embeddings

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — EXTRACT WINDOWS (no baseline)
# ─────────────────────────────────────────────────────────────────────────────

def run_phase1(proctor, window_pairs, noise_presets, baseline_files,
               output_dir: Path, batch_size: int, workers: int) -> tuple:
    """
    Returns (window_caches, baseline_profiles).
    window_caches: list[WindowCache]  — one per (audio × noise × window_config)
    baseline_profiles: list[BaselineProfile]
    """
    cache_path = output_dir / "phase1_cache.pkl"
    if cache_path.exists():
        print(f"[Phase 1] Cache found -> loading {cache_path}")
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        wc = data["window_caches"]
        bp = data["baseline_profiles"]
        print(f"[Phase 1] Loaded {len(wc)} window caches, {len(bp)} baseline profiles.")
        return wc, bp

    log_path = output_dir / "progress.log"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(LOG_HEADER_P1)

    # ── Pre-load & denoise ───────────────────────────────────────────────────
    print("[Phase 1] Loading & denoising session audio...")
    audio_cache = {}   # (audio_file, noise_name) -> np.ndarray
    gt_cache    = {}   # audio_file -> list[(start, end, role)]

    for af, jf in AUDIO_JSON_MAP.items():
        ap = SPLIT_DIR / af
        if not ap.exists():
            print(f"  SKIP (missing): {af}")
            continue
        gt_cache[af] = load_ground_truth(SPLIT_DIR / jf)
        for nn, nc in noise_presets.items():
            print(f"  {af[:28]}  noise={nn}", end="", flush=True)
            t0 = time.time()
            audio_cache[(af, nn)] = load_and_denoise(ap, nc)
            print(f"  -> {time.time()-t0:.1f}s  ({len(audio_cache[(af,nn)])/SR:.0f}s)")

    # ── Baseline profiles ────────────────────────────────────────────────────
    print("[Phase 1] Extracting baseline profiles...")
    baseline_profiles = []
    for bf in baseline_files:
        bp_path = SPLIT_DIR / bf
        if not bp_path.exists():
            print(f"  SKIP baseline (missing): {bf}")
            continue
        for nn, nc in noise_presets.items():
            print(f"  baseline={bf[:22]}  noise={nn}", end="", flush=True)
            t0 = time.time()
            audio = load_and_denoise(bp_path, nc)
            emb   = np.array(proctor.inference(proctor._waveform_dict(audio)))
            feats = _extract_voice_features(audio)
            baseline_profiles.append(BaselineProfile(
                baseline_file=bf, noise_preset=nn,
                embedding=emb, features=feats))
            print(f"  -> {time.time()-t0:.1f}s")

    # ── Window extraction loop ───────────────────────────────────────────────
    valid_audio = [f for f in AUDIO_JSON_MAP if (SPLIT_DIR / f).exists()]
    total_runs  = len(valid_audio) * len(noise_presets) * len(window_pairs)
    print(f"\n[Phase 1] {total_runs} window-extraction runs "
          f"({len(valid_audio)} audio x {len(noise_presets)} noise x {len(window_pairs)} window combos)")
    print(f"          batch_size={batch_size}  feature_workers={workers}\n")

    window_caches = []
    run_idx  = 0
    t_phase  = time.time()

    for af in valid_audio:
        gt = gt_cache[af]

        for nn in noise_presets:
            audio = audio_cache.get((af, nn))
            if audio is None:
                continue

            for ws, wst in window_pairs:
                run_idx += 1
                elapsed = time.time() - t_phase
                eta     = (elapsed / run_idx * (total_runs - run_idx)) if run_idx > 1 else 0
                print(f"[P1 {run_idx:3d}/{total_runs}] ETA {eta/60:4.0f}min  "
                      f"{af[:20]} | noise={nn:<10} | win={ws}s/{wst}s", flush=True)

                t0             = time.time()
                win_samples    = int(ws  * SR)
                step_samples   = int(wst * SR)
                total_samples  = len(audio)

                # ── Collect all valid chunks ──────────────────────────────
                chunks, starts, ends = [], [], []
                step = 0
                while True:
                    s_idx = step * step_samples
                    e_idx = s_idx + win_samples
                    if s_idx >= total_samples:
                        break
                    chunk = audio[s_idx : min(e_idx, total_samples)]
                    if len(chunk) < int(SR * 0.5):
                        break
                    chunks.append(chunk)
                    starts.append(s_idx / SR)
                    ends.append(min(e_idx, total_samples) / SR)
                    step += 1

                if not chunks:
                    run_idx += 0
                    continue

                t_emb = time.time()
                # ── Batch GPU embeddings ──────────────────────────────────
                embeddings = extract_embeddings_batched(proctor, chunks, batch_size)
                t_emb_done = time.time()

                # ── Parallel CPU features ─────────────────────────────────
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    all_feats = list(ex.map(_extract_voice_features, chunks))
                t_feat_done = time.time()

                # ── Build RawWindow list ──────────────────────────────────
                raw_windows = []
                for i, chunk in enumerate(chunks):
                    rms = float(np.sqrt(np.mean(chunk ** 2)))
                    raw_windows.append(RawWindow(
                        start=starts[i], end=ends[i],
                        rms=rms,
                        embedding=embeddings[i],
                        features=all_feats[i],
                    ))

                gt_labels = label_windows_bulk(raw_windows, gt)

                elapsed_run = time.time() - t0
                eta_min     = ((time.time() - t_phase) / run_idx * (total_runs - run_idx)) / 60

                print(f"  -> {len(chunks)} windows | "
                      f"emb={t_emb_done-t_emb:.1f}s feat={t_feat_done-t_emb_done:.1f}s "
                      f"total={elapsed_run:.1f}s", flush=True)

                wc = WindowCache(
                    audio_file=af, noise_preset=nn,
                    window_sec=ws, window_step=wst,
                    windows=raw_windows,
                    ground_truth=gt,
                    gt_labels=gt_labels,
                )
                window_caches.append(wc)
                log_p1(log_path, run_idx, total_runs, wc,
                       len(raw_windows), elapsed_run, eta_min)

    # ── Save cache ───────────────────────────────────────────────────────────
    print(f"\n[Phase 1] Saving cache ({len(window_caches)} window caches) -> {cache_path}")
    with open(cache_path, "wb") as f:
        pickle.dump({"window_caches": window_caches,
                     "baseline_profiles": baseline_profiles}, f)
    print("[Phase 1] Cache saved.")
    return window_caches, baseline_profiles

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — VECTORISED PARAMETER SWEEP
# ─────────────────────────────────────────────────────────────────────────────

def build_sim_matrix(windows: list, bl: BaselineProfile) -> np.ndarray:
    """
    Compute per-feature similarity for every window against the baseline.
    Returns float32 array of shape (N, 6) in FEATURE_NAMES order.
    """
    N = len(windows)
    mat = np.full((N, len(FEATURE_NAMES)), 0.5, dtype=np.float32)
    for i, w in enumerate(windows):
        sims = _compare_features(bl.features, w.features, bl.embedding, w.embedding)
        for j, fn in enumerate(FEATURE_NAMES):
            mat[i, j] = sims.get(fn, 0.5)
    return mat


def apply_min_flagged(flagged_mask: np.ndarray, starts: np.ndarray,
                       ends: np.ndarray, min_dur: float) -> np.ndarray:
    """
    Given a bool mask of flagged windows, merge contiguous groups and
    un-flag groups whose merged duration < min_dur.
    Returns the corrected mask (same shape, bool).
    """
    if not flagged_mask.any():
        return flagged_mask.copy()

    out = flagged_mask.copy()
    flagged_idx = np.where(flagged_mask)[0].tolist()

    # Build merged segments from flagged times
    times   = [(starts[i], ends[i]) for i in flagged_idx]
    merged  = merge_windows(times)
    short   = {(s, e) for s, e in merged if (e - s) < min_dur}

    if not short:
        return out

    for i in flagged_idx:
        ws, we = starts[i], ends[i]
        if any(ms <= ws and ws < me for ms, me in short):
            out[i] = False   # un-flag: belongs to a short burst
    return out


CSV_COLUMNS = [
    "audio_file", "baseline_file", "noise_preset", "window_sec", "window_step",
    "weight_preset", "confidence_threshold", "rms_silence_threshold",
    "min_flagged_duration", "cluster_distance_threshold",
    "accuracy", "precision_user", "recall_user", "f1_user",
    "precision_agent", "recall_agent", "f1_agent", "macro_f1",
    "tp", "tn", "fp", "fn", "n_evaluated",
]


def run_phase2(window_caches: list, baseline_profiles: list,
               phase2_params: dict, output_dir: Path):
    print("\n[Phase 2] Starting vectorised parameter sweep...")

    log_path = output_dir / "progress.log"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + LOG_HEADER_P2)

    p2_keys    = list(phase2_params.keys())
    p2_combos  = list(itertools.product(*[phase2_params[k] for k in p2_keys]))
    wt_names   = list(WEIGHT_PRESETS.keys())
    # Weight matrix: (n_presets, n_features)
    wt_matrix  = np.array([[WEIGHT_PRESETS[n][f] for f in FEATURE_NAMES]
                            for n in wt_names], dtype=np.float32)

    # Build index: noise_preset -> baseline_profiles
    bl_by_noise: dict[str, list] = {}
    for bl in baseline_profiles:
        bl_by_noise.setdefault(bl.noise_preset, []).append(bl)

    total_p2 = len(window_caches) * len(baseline_profiles) * len(p2_combos) * len(wt_names)
    print(f"[Phase 2] {len(window_caches)} window-caches x {len(baseline_profiles)} baselines "
          f"x {len(p2_combos)} p2-combos x {len(wt_names)} weight-presets = {total_p2:,} evals")

    csv_path = output_dir / "results.csv"
    agg_map  = {}   # full_key -> list of metric dicts
    row_count = 0
    run_idx  = 0
    total_runs = len(window_caches) * len(baseline_profiles)
    t_phase  = time.time()

    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for wc in window_caches:
            # Only pair with baselines that share the same noise preset
            matching_bls = bl_by_noise.get(wc.noise_preset, [])
            if not matching_bls:
                continue

            N      = len(wc.windows)
            starts = np.array([w.start for w in wc.windows], dtype=np.float32)
            ends   = np.array([w.end   for w in wc.windows], dtype=np.float32)
            rms    = np.array([w.rms   for w in wc.windows], dtype=np.float32)

            for bl in matching_bls:
                run_idx += 1
                print(f"[P2 {run_idx:4d}/{total_runs}]  "
                      f"{wc.audio_file[:20]} | noise={wc.noise_preset:<10} | "
                      f"win={wc.window_sec}/{wc.window_step} | "
                      f"base={bl.baseline_file[:18]}", flush=True)
                t0 = time.time()

                # (N, 6) similarity matrix for this (window_cache, baseline) pair
                sim_mat = build_sim_matrix(wc.windows, bl)

                # (N, n_presets) confidence scores — one column per weight preset
                # conf[i, j] = sum(sim_mat[i] * wt_matrix[j]) * 100
                conf_all = (sim_mat @ wt_matrix.T) * 100.0   # (N, n_presets)

                run_evals = 0
                run_rows  = []
                best_mf1  = 0.0

                for combo in p2_combos:
                    params = dict(zip(p2_keys, combo))
                    rms_thresh  = params["rms_silence_threshold"]
                    conf_thresh = params["confidence_threshold"]
                    min_flagged = params["min_flagged_duration"]
                    cdt         = params["cluster_distance_threshold"]

                    rms_mask = rms >= rms_thresh           # (N,) — passes silence filter
                    active   = rms_mask & (wc.gt_labels > 0)   # exclude silence from metrics

                    if not active.any():
                        continue

                    for wi, wn in enumerate(wt_names):
                        conf = conf_all[:, wi]             # (N,)
                        flagged_mask = rms_mask & (conf < conf_thresh)

                        # Apply min_flagged_duration filter
                        if flagged_mask.any():
                            flagged_mask = apply_min_flagged(
                                flagged_mask, starts, ends, min_flagged)

                        # Predictions for active (non-silence, above RMS) windows
                        pred_agent = flagged_mask & active  # True -> agent prediction
                        pred_user  = (~flagged_mask) & active & rms_mask

                        gt_user  = (wc.gt_labels == 1) & active
                        gt_agent = (wc.gt_labels == 2) & active

                        tp = int(np.sum(pred_user  & gt_user))
                        fn = int(np.sum(pred_agent & gt_user))
                        fp = int(np.sum(pred_user  & gt_agent))
                        tn = int(np.sum(pred_agent & gt_agent))
                        total = tp + tn + fp + fn
                        if total == 0:
                            continue

                        pu = tp/(tp+fp) if (tp+fp) else 0.0
                        ru = tp/(tp+fn) if (tp+fn) else 0.0
                        fu = 2*pu*ru/(pu+ru) if (pu+ru) else 0.0
                        pa = tn/(tn+fn) if (tn+fn) else 0.0
                        ra = tn/(tn+fp) if (tn+fp) else 0.0
                        fa = 2*pa*ra/(pa+ra) if (pa+ra) else 0.0
                        mf1 = (fu + fa) / 2

                        if mf1 > best_mf1:
                            best_mf1 = mf1

                        m = {
                            "accuracy":        round((tp+tn)/total, 4),
                            "precision_user":  round(pu, 4),
                            "recall_user":     round(ru, 4),
                            "f1_user":         round(fu, 4),
                            "precision_agent": round(pa, 4),
                            "recall_agent":    round(ra, 4),
                            "f1_agent":        round(fa, 4),
                            "macro_f1":        round(mf1, 4),
                            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                            "n_evaluated": total,
                        }

                        full_key = (wn, conf_thresh, rms_thresh, min_flagged, cdt,
                                    bl.baseline_file, wc.noise_preset,
                                    wc.window_sec, wc.window_step)
                        agg_map.setdefault(full_key, []).append(m)

                        run_rows.append({
                            "audio_file":                 wc.audio_file,
                            "baseline_file":              bl.baseline_file,
                            "noise_preset":               wc.noise_preset,
                            "window_sec":                 wc.window_sec,
                            "window_step":                wc.window_step,
                            "weight_preset":              wn,
                            "confidence_threshold":       conf_thresh,
                            "rms_silence_threshold":      rms_thresh,
                            "min_flagged_duration":       min_flagged,
                            "cluster_distance_threshold": cdt,
                            **m,
                        })
                        run_evals += 1

                writer.writerows(run_rows)
                row_count += len(run_rows)
                csvfile.flush()

                elapsed_run = time.time() - t0
                total_elapsed = time.time() - t_phase
                rate = row_count / total_elapsed if total_elapsed else 0
                print(f"  -> {run_evals:,} evals | {elapsed_run:.1f}s | "
                      f"best_mf1={best_mf1:.4f} | total {row_count:,} rows ({rate:.0f}/s)",
                      flush=True)

                log_p2(log_path, run_idx, total_runs, wc,
                       bl.baseline_file, run_evals, elapsed_run, best_mf1)

    print(f"\n[Phase 2] CSV saved ({row_count:,} rows): {csv_path}")

    # ── Aggregate & rank ─────────────────────────────────────────────────────
    print("[Phase 2] Ranking by aggregate macro F1 ...")
    ranked = []
    for (wn, ct, rt, mf, cdt, bfn, np_, ws, wst), mets in agg_map.items():
        tp = sum(m["tp"] for m in mets)
        tn = sum(m["tn"] for m in mets)
        fp = sum(m["fp"] for m in mets)
        fn = sum(m["fn"] for m in mets)
        n  = tp + tn + fp + fn
        if n == 0:
            continue
        pu = tp/(tp+fp) if (tp+fp) else 0.0
        ru = tp/(tp+fn) if (tp+fn) else 0.0
        fu = 2*pu*ru/(pu+ru) if (pu+ru) else 0.0
        pa = tn/(tn+fn) if (tn+fn) else 0.0
        ra = tn/(tn+fp) if (tn+fp) else 0.0
        fa = 2*pa*ra/(pa+ra) if (pa+ra) else 0.0
        mf1 = (fu + fa) / 2
        ranked.append({
            "weight_preset": wn, "confidence_threshold": ct,
            "rms_silence_threshold": rt, "min_flagged_duration": mf,
            "cluster_distance_threshold": cdt,
            "baseline_file": bfn, "noise_preset": np_,
            "window_sec": ws, "window_step": wst,
            "macro_f1": round(mf1, 4),
            "f1_user": round(fu, 4), "f1_agent": round(fa, 4),
            "accuracy": round((tp+tn)/n, 4),
            "precision_user": round(pu, 4), "recall_user": round(ru, 4),
            "precision_agent": round(pa, 4), "recall_agent": round(ra, 4),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "n_evaluated": n, "n_audio_files": len(mets),
        })

    ranked.sort(key=lambda x: x["macro_f1"], reverse=True)

    summary = {
        "total_rows_in_csv": row_count,
        "total_unique_combos": len(ranked),
        "current_defaults": {
            "weight_preset": "current", "confidence_threshold": 35,
            "rms_silence_threshold": 0.0125, "min_flagged_duration": 3.0,
            "cluster_distance_threshold": 0.8, "noise_preset": "current",
            "window_sec": 2.0, "window_step": 2.0,
        },
        "top_50_by_macro_f1": ranked[:50],
    }
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Phase 2] Summary saved: {summary_path}")

    print("\n" + "="*65)
    print("TOP 5 PARAMETER COMBINATIONS  (aggregate macro F1)")
    print("="*65)
    for i, c in enumerate(ranked[:5], 1):
        print(f"\n#{i}  macro_f1={c['macro_f1']:.4f}  "
              f"f1_user={c['f1_user']:.4f}  f1_agent={c['f1_agent']:.4f}  "
              f"acc={c['accuracy']:.4f}")
        print(f"     weights={c['weight_preset']:20s}  thresh={c['confidence_threshold']}")
        print(f"     window={c['window_sec']}s/{c['window_step']}s  noise={c['noise_preset']}")
        print(f"     rms={c['rms_silence_threshold']}  min_flagged={c['min_flagged_duration']}s  "
              f"cluster={c['cluster_distance_threshold']}")
        print(f"     baseline={c['baseline_file']}")
        print(f"     TP={c['tp']} TN={c['tn']} FP={c['fp']} FN={c['fn']}  (n={c['n_evaluated']})")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    pa = argparse.ArgumentParser(description="Audio Proctoring Parameter Sweep")
    pa.add_argument("--quick",        action="store_true")
    pa.add_argument("--phase1-only",  action="store_true")
    pa.add_argument("--phase2-only",  action="store_true")
    pa.add_argument("--output-dir",   default="sweep_results")
    pa.add_argument("--batch-size",   type=int, default=32,
                    help="GPU batch size for embedding extraction")
    pa.add_argument("--workers",      type=int, default=4,
                    help="CPU threads for parallel feature extraction")
    args = pa.parse_args()

    output_dir = SPLIT_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        print("QUICK mode")
        window_pairs  = WINDOW_PAIRS_QUICK
        noise_presets = NOISE_PRESETS_QUICK
        baselines     = BASELINE_FILES_QUICK
        phase2_params = PHASE2_PARAMS_QUICK
    else:
        window_pairs  = WINDOW_PAIRS
        noise_presets = NOISE_PRESETS
        baselines     = BASELINE_FILES
        phase2_params = PHASE2_PARAMS

    # HF token
    hf_token = os.environ.get("HF_TOKEN", "")
    env_path = BACKEND_DIR / ".env"
    if not hf_token and env_path.exists():
        with open(env_path) as f:
            for line in f:
                if line.startswith("HF_TOKEN="):
                    hf_token = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not hf_token:
        print("ERROR: HF_TOKEN not found in backend/.env or environment.")
        sys.exit(1)

    if not args.phase2_only:
        print("Loading AudioProctor models ...")
        proctor = AudioProctor(hf_token)
        wcs, bls = run_phase1(proctor, window_pairs, noise_presets, baselines,
                              output_dir, args.batch_size, args.workers)
    else:
        cp = output_dir / "phase1_cache.pkl"
        if not cp.exists():
            print(f"ERROR: {cp} not found. Run Phase 1 first.")
            sys.exit(1)
        with open(cp, "rb") as f:
            data = pickle.load(f)
        wcs = data["window_caches"]
        bls = data["baseline_profiles"]
        print(f"Loaded {len(wcs)} window caches, {len(bls)} baseline profiles.")

    if not args.phase1_only:
        run_phase2(wcs, bls, phase2_params, output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
