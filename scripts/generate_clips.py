"""
Clip Generation Script
======================
Generate motion clips from pose sequences using sliding window.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass, asdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ClipConfig:
    """Configuration for clip generation."""
    window_seconds: float = 8.0
    step_seconds: float = 4.0
    min_confidence_threshold: float = 0.6
    max_missing_ratio: float = 0.05
    max_foot_out_of_frame_ratio: float = 0.1
    left_hip_idx: int = 23
    right_hip_idx: int = 24


@dataclass
class ClipMetadata:
    """Metadata for a clip."""
    video_id: str
    clip_id: str
    start_frame: int
    end_frame: int
    fps: int
    duration_sec: float
    quality: dict
    tags: list


def compute_root_trajectory(
    keypoints: np.ndarray,
    left_hip_idx: int = 23,
    right_hip_idx: int = 24
) -> np.ndarray:
    """
    Compute root (hip center) trajectory from keypoints.
    
    The root is computed as the midpoint of left and right hip.
    
    Args:
        keypoints: (T, 33, 3) array of keypoints
        left_hip_idx: Index of left hip
        right_hip_idx: Index of right hip
    
    Returns:
        root: (T, 3) array of root positions
    """
    T = keypoints.shape[0]
    root = np.zeros((T, 3), dtype=np.float32)
    
    for t in range(T):
        left_hip = keypoints[t, left_hip_idx]
        right_hip = keypoints[t, right_hip_idx]
        
        # Check if hips are valid (confidence > 0)
        if left_hip[2] > 0 and right_hip[2] > 0:
            root[t] = (left_hip + right_hip) / 2
        else:
            root[t] = np.array([np.nan, np.nan, np.nan], dtype=np.float32)
    
    return root


def compute_velocity(
    data: np.ndarray,
    order: int = 1
) -> np.ndarray:
    """
    Compute velocity (finite difference) of motion data.
    
    Args:
        data: (T, ...) array
        order: Order of differentiation (1=velocity, 2=acceleration)
    
    Returns:
        velocity: (T, ...) array with NaN at boundaries
    """
    vel = np.zeros_like(data)
    
    for _ in range(order):
        for t in range(1, data.shape[0]):
            vel[t] = data[t] - data[t-1]
        data = vel.copy()
    
    # Set first frame to NaN for proper boundary handling
    vel[0] = np.nan
    
    return vel


def assess_quality(
    keypoints: np.ndarray,
    confidence: np.ndarray,
    config: ClipConfig
) -> Dict:
    """
    Assess the quality of a clip.
    
    Returns:
        Dictionary with quality metrics
    """
    T = keypoints.shape[0]
    
    # Mean confidence
    mean_conf = float(np.mean(confidence))
    
    # Missing ratio (frames with very low confidence)
    missing = np.sum(confidence < 0.1, axis=1)  # frames with any keypoint missing
    missing_ratio = float(np.mean(missing > 0))
    
    # Foot out of frame ratio (foot keypoints near edges)
    foot_indices = [27, 28, 29, 30, 31, 32]  # ankles, heels, foot indices
    
    # Assuming normalized coordinates 0-1
    foot_out = 0
    for idx in foot_indices:
        x_out = np.sum((keypoints[:, idx, 0] < 0.05) | (keypoints[:, idx, 0] > 0.95))
        y_out = np.sum((keypoints[:, idx, 1] < 0.05) | (keypoints[:, idx, 1] > 0.95))
        foot_out += x_out + y_out
    
    foot_out_of_frame_ratio = foot_out / (T * len(foot_indices))
    
    return {
        'mean_confidence': mean_conf,
        'missing_ratio': missing_ratio,
        'foot_out_of_frame_ratio': foot_out_of_frame_ratio,
        'passes_quality': (
            mean_conf >= config.min_confidence_threshold and
            missing_ratio <= config.max_missing_ratio and
            foot_out_of_frame_ratio <= config.max_foot_out_of_frame_ratio
        )
    }


def generate_clips_from_pose(
    video_id: str,
    pose_dir: str,
    output_dir: str,
    fps: int,
    config: Optional[ClipConfig] = None,
    tags: List[str] = None
) -> List[Dict]:
    """
    Generate clips from pose sequence using sliding window.
    
    Args:
        video_id: Video identifier (e.g., "0001")
        pose_dir: Directory containing pose files
        output_dir: Base output directory for clips
        fps: Frames per second
        config: Clip configuration
        tags: Optional tags for the clips
    
    Returns:
        List of clip information dictionaries
    """
    if config is None:
        config = ClipConfig()
    
    if tags is None:
        tags = ["dance", "solo", "clean"]
    
    pose_path = Path(pose_dir) / video_id
    
    # Load keypoints and confidence
    keypoints = np.load(pose_path / "keypoints_33_xyz.npy")  # (T, 33, 3)
    confidence = np.load(pose_path / "confidence_33.npy")    # (T, 33)
    
    T = keypoints.shape[0]
    logger.info(f"Video {video_id}: {T} frames @ {fps}fps")
    
    # Window parameters
    window_frames = int(config.window_seconds * fps)
    step_frames = int(config.step_seconds * fps)
    
    # Ensure minimum clip length (at least 2 seconds)
    if window_frames < 2 * fps:
        window_frames = int(2 * fps)
    
    clips = []
    clip_idx = 0
    start = 0
    
    output_base = Path(output_dir) / video_id
    output_base.mkdir(parents=True, exist_ok=True)
    
    while start + window_frames <= T:
        end = start + window_frames
        
        # Extract clip data
        clip_kp = keypoints[start:end]      # (L, 33, 3)
        clip_conf = confidence[start:end]    # (L, 33)
        
        # Assess quality
        quality = assess_quality(clip_kp, clip_conf, config)
        
        if not quality['passes_quality']:
            logger.info(f"Clip {clip_idx} failed quality check, skipping")
            start += step_frames
            continue
        
        # Compute root trajectory
        root = compute_root_trajectory(
            clip_kp,
            config.left_hip_idx,
            config.right_hip_idx
        )
        
        # Compute velocity
        vel = compute_velocity(clip_kp)
        
        # Save clip
        clip_id = f"clip_{video_id}_{start:04d}_{end-1:04d}"
        clip_dir = output_base / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        
        # Save motion data
        np.savez(
            clip_dir / "motion.npz",
            kp=clip_kp,
            conf=clip_conf,
            vel=vel,
            root=root
        )
        
        # Save metadata
        clip_meta = ClipMetadata(
            video_id=video_id,
            clip_id=clip_id,
            start_frame=start,
            end_frame=end - 1,
            fps=fps,
            duration_sec=window_frames / fps,
            quality={
                'mean_conf': quality['mean_confidence'],
                'missing_ratio': quality['missing_ratio'],
                'foot_out_of_frame_ratio': quality['foot_out_of_frame_ratio']
            },
            tags=tags
        )
        
        with open(clip_dir / "meta.json", 'w') as f:
            json.dump(asdict(clip_meta), f, indent=2)
        
        clips.append({
            'clip_id': clip_id,
            'clip_dir': str(clip_dir),
            'start_frame': start,
            'end_frame': end - 1,
            'quality': quality
        })
        
        logger.info(f"Generated: {clip_id} (frames {start}-{end-1}, "
                    f"conf={quality['mean_confidence']:.3f})")
        
        clip_idx += 1
        start += step_frames
    
    logger.info(f"Video {video_id}: Generated {len(clips)} clips")
    return clips


def batch_generate_clips(
    pose_dir: str,
    output_dir: str,
    config: Optional[ClipConfig] = None,
    video_ids: List[str] = None
) -> Dict[str, List[Dict]]:
    """
    Generate clips for multiple videos.
    
    Args:
        pose_dir: Base directory containing pose folders
        output_dir: Base output directory
        config: Clip configuration
        video_ids: Specific video IDs to process (None for all)
    
    Returns:
        Dictionary mapping video_id -> list of clips
    """
    if video_ids is None:
        pose_path = Path(pose_dir)
        video_ids = sorted([d.name for d in pose_path.iterdir() if d.is_dir()])
    
    all_clips = {}
    
    for video_id in video_ids:
        # Load metadata to get fps
        meta_path = Path(pose_dir) / video_id / "meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            fps = meta['fps']
        else:
            logger.warning(f"No metadata found for {video_id}, using default fps=30")
            fps = 30
        
        clips = generate_clips_from_pose(
            video_id,
            pose_dir,
            output_dir,
            fps,
            config
        )
        all_clips[video_id] = clips
    
    return all_clips


if __name__ == "__main__":
    import argparse
    from yaml import safe_load
    
    parser = argparse.ArgumentParser(description='Generate motion clips from pose sequences')
    parser.add_argument('--pose-dir', '-p', default='pose',
                        help='Directory containing pose data')
    parser.add_argument('--output', '-o', default='clips',
                        help='Output directory for clips')
    parser.add_argument('--video-id', '-i', 
                        help='Specific video ID to process')
    parser.add_argument('--window', '-w', type=float, default=8.0,
                        help='Window size in seconds')
    parser.add_argument('--step', '-s', type=float, default=4.0,
                        help='Step size in seconds')
    parser.add_argument('--config', '-c', default='configs/params.yaml',
                        help='Configuration file')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config) as f:
        params = safe_load(f)
    
    clip_config = ClipConfig(
        window_seconds=args.window,
        step_seconds=args.step,
        min_confidence_threshold=params.get('clip', {}).get('min_confidence_threshold', 0.6),
        max_missing_ratio=params.get('clip', {}).get('max_missing_ratio', 0.05),
        max_foot_out_of_frame_ratio=params.get('clip', {}).get('max_foot_out_of_frame_ratio', 0.1),
        left_hip_idx=params.get('root', {}).get('left_hip_idx', 23),
        right_hip_idx=params.get('root', {}).get('right_hip_idx', 24)
    )
    
    if args.video_id:
        clips = generate_clips_from_pose(
            args.video_id,
            args.pose_dir,
            args.output,
            fps=30,  # Default, will be overridden if meta.json exists
            config=clip_config
        )
        print(f"Generated {len(clips)} clips for video {args.video_id}")
    else:
        all_clips = batch_generate_clips(
            args.pose_dir,
            args.output,
            clip_config
        )
        total = sum(len(v) for v in all_clips.values())
        print(f"Generated {total} clips across {len(all_clips)} videos")

