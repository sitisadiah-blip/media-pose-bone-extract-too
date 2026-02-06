"""
Pose Extraction Script
======================
Extract pose keypoints from video using MediaPipe Pose (new Tasks API).
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PoseConfig:
    """Configuration for pose extraction."""
    model: str = "mediapipe_pose"
    keypoint_count: int = 33
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class VideoMetadata:
    """Metadata for extraction."""
    video_id: str
    source_video: str
    processed_video: str
    fps: int
    resolution: list
    pose_model: str
    keypoint_layout: str
    coord_system: str
    total_frames: int = 0
    notes: str = ""


def get_video_info(video_path: str) -> Tuple[int, int, float, int]:
    """Get video information."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    cap.release()
    return width, height, fps, frame_count


def extract_pose(
    video_path: str,
    output_dir: str,
    video_id: str,
    config: Optional[PoseConfig] = None
) -> Dict:
    """
    Extract pose from a video file using MediaPipe Tasks API.
    """
    if config is None:
        config = PoseConfig()
    
    output_path = Path(output_dir) / video_id
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get video info
    width, height, fps, frame_count = get_video_info(video_path)
    logger.info(f"Video: {video_path}")
    logger.info(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {frame_count}")
    
    # Download model if needed
    model_path = Path.home() / ".cache/mediapipe/pose_landmarker_full.task"
    
    if not model_path.exists():
        logger.info("Downloading MediaPipe pose model...")
        os.makedirs(model_path.parent, exist_ok=True)
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
        urllib.request.urlretrieve(url, str(model_path))
    
    # Import MediaPipe Tasks Vision
    from mediapipe.tasks.python import vision
    
    # Create pose landmarker
    base_options = BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=config.min_detection_confidence,
        min_pose_presence_confidence=config.min_tracking_confidence
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    
    # Arrays to store results
    keypoints_list = []
    confidence_list = []
    
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    timestamp_ms = 0
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
    # Create MediaPipe Image
        from mediapipe import Image as MPImage
        from mediapipe import ImageFormat
        mp_image = MPImage(
            image_format=ImageFormat.SRGB,
            data=frame_rgb
        )
        
        # Detect pose
        results = landmarker.detect_for_video(mp_image, int(timestamp_ms))
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            
            keypoints = np.zeros((33, 3), dtype=np.float32)
            confidence = np.zeros(33, dtype=np.float32)
            
            for i, landmark in enumerate(landmarks):
                keypoints[i, 0] = landmark.x
                keypoints[i, 1] = landmark.y
                keypoints[i, 2] = landmark.z
                confidence[i] = landmark.presence
            
            keypoints_list.append(keypoints)
            confidence_list.append(confidence)
        else:
            keypoints_list.append(np.zeros((33, 3), dtype=np.float32))
            confidence_list.append(np.zeros(33, dtype=np.float32))
        
        frame_idx += 1
        timestamp_ms += 1000 / fps
        
        if frame_idx % 100 == 0:
            logger.info(f"Processed {frame_idx}/{frame_count} frames")
    
    cap.release()
    
    # Convert to numpy arrays
    keypoints = np.stack(keypoints_list, axis=0)
    confidence = np.stack(confidence_list, axis=0)
    
    # Save keypoints and confidence
    np.save(output_path / "keypoints_33_xyz.npy", keypoints)
    np.save(output_path / "confidence_33.npy", confidence)
    logger.info(f"Saved: keypoints shape: {keypoints.shape}")
    logger.info(f"Saved: confidence shape: {confidence.shape}")
    
    # Save metadata
    meta = VideoMetadata(
        video_id=video_id,
        source_video=f"raw_videos/{video_id}_raw.mp4",
        processed_video="N/A (used raw video)",
        fps=int(fps),
        resolution=[width, height],
        pose_model="mediapipe_pose_full",
        keypoint_layout="mediapipe_33",
        coord_system="normalized_image_xyz",
        total_frames=frame_idx,
        notes="single-person, fixed camera"
    )
    
    with open(output_path / "meta.json", 'w') as f:
        json.dump(asdict(meta), f, indent=2)
    logger.info(f"Saved: meta.json")
    
    # Generate pose preview
    preview_path = output_path / "preview_pose.mp4"
    generate_pose_preview(video_path, str(output_path / "keypoints_33_xyz.npy"), str(preview_path), fps)
    
    return {
        'video_id': video_id,
        'output_dir': str(output_path),
        'total_frames': frame_idx,
        'mean_confidence': float(np.mean(confidence)),
        'preview_path': str(preview_path)
    }


def generate_pose_preview(video_path, keypoints_path, output_path, fps):
    """Generate a video overlay with pose skeleton."""
    keypoints = np.load(keypoints_path)
    
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # MediaPipe connections
    connections = [
        (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
        (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31),
        (24, 26), (26, 28), (28, 30), (28, 32)
    ]
    
    frame_idx = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        if frame_idx < len(keypoints):
            kp = keypoints[frame_idx]
            
            # Draw connections
            for i1, i2 in connections:
                if i1 < len(kp) and i2 < len(kp):
                    x1, y1 = int(kp[i1, 0] * width), int(kp[i1, 1] * height)
                    x2, y2 = int(kp[i2, 0] * width), int(kp[i2, 1] * height)
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw keypoints
            for i in range(min(33, len(kp))):
                x, y = int(kp[i, 0] * width), int(kp[i, 1] * height)
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
            
            cv2.putText(frame, f"Frame: {frame_idx}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    logger.info(f"Generated preview: {output_path}")


# Add missing import
from mediapipe.tasks.python import BaseOptions


if __name__ == "__main__":
    import argparse
    from yaml import safe_load
    
    parser = argparse.ArgumentParser(description='Extract pose from dance videos')
    parser.add_argument('video', nargs='?', default='raw_videos',
                        help='Input video or directory')
    parser.add_argument('--output', '-o', default='pose',
                        help='Output directory')
    parser.add_argument('--id', 
                        help='Video ID (for single video)')
    parser.add_argument('--config', '-c', default='configs/params.yaml',
                        help='Configuration file')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config) as f:
        params = safe_load(f)
    
    config = PoseConfig(
        model=params.get('pose', {}).get('model', 'mediapipe_pose'),
        min_detection_confidence=params.get('pose', {}).get('min_detection_confidence', 0.5),
        min_tracking_confidence=params.get('pose', {}).get('min_tracking_confidence', 0.5)
    )
    
    if Path(args.video).is_file():
        video_id = args.id or Path(args.video).stem.split('_')[0]
        result = extract_pose(args.video, args.output, video_id, config)
        print(f"Extraction complete: {result}")
    else:
        video_path = Path(args.video)
        videos = sorted(video_path.glob('*.mp4'))
        
        for video_file in videos:
            video_id = video_file.stem.split('_')[0]
            result = extract_pose(str(video_file), args.output, video_id, config)
            print(f"Video {result['video_id']}: {result['total_frames']} frames, "
                  f"mean confidence: {result['mean_confidence']:.3f}")

