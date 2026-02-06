"""
Video Preprocessing Script
==========================
Standardizes video format (fps, resolution, codec)
"""

import subprocess
import sys
from pathlib import Path
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_video_info(video_path: str) -> Tuple[int, int, float]:
    """
    Get video information using ffprobe.
    
    Returns:
        (width, height, fps)
    """
    cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate',
        '-of', 'csv=p=0',
        video_path
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout.strip()
    
    if output:
        parts = output.split(',')
        width = int(parts[0])
        height = int(parts[1])
        fps_parts = parts[2].split('/')
        fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else float(parts[2])
        return width, height, fps
    
    return 0, 0, 0.0


def preprocess_video(
    input_path: str,
    output_path: str,
    target_fps: float = 30.0,
    target_resolution: Tuple[int, int] = (1280, 720),
    overwrite: bool = True
) -> bool:
    """
    Standardize video format.
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        target_fps: Target FPS
        target_resolution: (width, height)
        overwrite: Whether to overwrite output file
    
    Returns:
        True if successful
    """
    input_file = Path(input_path)
    output_file = Path(output_path)
    
    if not input_file.exists():
        logger.error(f"Input video not found: {input_path}")
        return False
    
    if output_file.exists() and not overwrite:
        logger.info(f"Output already exists: {output_path}")
        return True
    
    # Build ffmpeg command
    cmd = [
        'ffmpeg', '-y' if overwrite else '-n',
        '-i', str(input_file),
        '-vf', f"fps={target_fps},scale={target_resolution[0]}:{target_resolution[1]}:force_original_aspect_ratio=decrease,pad={target_resolution[0]}:{target_resolution[1]}:(ow-iw)/2:(oh-ih)/2",
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',
        '-c:a', 'aac',
        '-b:a', '128k',
        str(output_file)
    ]
    
    logger.info(f"Processing: {input_file.name} -> {output_file.name}")
    logger.info(f"Target: {target_fps}fps, {target_resolution[0]}x{target_resolution[1]}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        logger.error(f"FFmpeg error: {result.stderr}")
        return False
    
    logger.info(f"Successfully processed: {output_path}")
    return True


def batch_preprocess(
    input_dir: str,
    output_dir: str,
    target_fps: float = 30.0,
    target_resolution: Tuple[int, int] = (1280, 720),
    video_id_start: int = 1
) -> dict:
    """
    Batch process all videos in a directory.
    
    Returns:
        Dict mapping video_id -> output_path
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    video_files = sorted(input_path.glob('*.mp4'))
    results = {}
    
    for idx, video_file in enumerate(video_files, start=video_id_start):
        video_id = f"{idx:04d}"
        output_file = output_path / f"{video_id}_clean_{target_resolution[0]}x{target_resolution[1]}_{int(target_fps)}fps.mp4"
        
        success = preprocess_video(
            str(video_file),
            str(output_file),
            target_fps,
            target_resolution
        )
        
        results[video_id] = {
            'input': str(video_file),
            'output': str(output_file),
            'success': success
        }
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess dance videos')
    parser.add_argument('input', nargs='?', default='raw_videos',
                        help='Input video or directory')
    parser.add_argument('--output', '-o', default='processed_videos',
                        help='Output directory')
    parser.add_argument('--fps', type=float, default=30,
                        help='Target FPS')
    parser.add_argument('--width', type=int, default=1280,
                        help='Target width')
    parser.add_argument('--height', type=int, default=720,
                        help='Target height')
    parser.add_argument('--single', '-s', 
                        help='Process single video file')
    
    args = parser.parse_args()
    
    if args.single:
        # Process single video
        output_name = Path(args.single).stem + f"_clean_{args.width}x{args.height}_{int(args.fps)}fps.mp4"
        output_path = Path(args.output) / output_name
        preprocess_video(args.single, str(output_path), args.fps, (args.width, args.height))
    else:
        # Batch process
        batch_preprocess(
            args.input,
            args.output,
            args.fps,
            (args.width, args.height)
        )

