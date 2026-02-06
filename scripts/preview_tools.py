"""
Preview and Visualization Tools
===============================
Tools for visualizing pose data and clips.
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MediaPipe connections for skeleton visualization
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32)
]


# Color scheme for skeleton
COLORS = {
    'head': (0, 255, 0),
    'body': (255, 0, 0),
    'left': (0, 0, 255),
    'right': (255, 255, 0),
    'default': (0, 255, 255)
}


def get_keypoint_color(idx):
    """Get color for a keypoint based on its index."""
    head_indices = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
    body_indices = {11, 12, 23, 24}
    left_indices = {13, 15, 17, 19, 21, 25, 27, 29, 31}
    right_indices = {14, 16, 18, 20, 22, 26, 28, 30, 32}
    
    if idx in head_indices:
        return COLORS['head']
    elif idx in body_indices:
        return COLORS['body']
    elif idx in left_indices:
        return COLORS['left']
    elif idx in right_indices:
        return COLORS['right']
    return COLORS['default']


def draw_skeleton(frame, keypoints, confidence=None, thickness=2, circle_radius=3):
    """Draw pose skeleton on a frame."""
    h, w = frame.shape[:2]
    
    # Draw connections
    for idx1, idx2 in POSE_CONNECTIONS:
        if confidence is not None:
            conf1, conf2 = confidence[idx1], confidence[idx2]
            if conf1 < 0.3 or conf2 < 0.3:
                continue
        
        kp1 = keypoints[idx1]
        kp2 = keypoints[idx2]
        
        x1, y1 = int(kp1[0] * w), int(kp1[1] * h)
        x2, y2 = int(kp2[0] * w), int(kp2[1] * h)
        
        color = get_keypoint_color(idx1)
        cv2.line(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Draw keypoints
    num_kp = min(len(keypoints), 33)
    for i in range(num_kp):
        kp = keypoints[i]
        
        if confidence is not None and confidence[i] < 0.3:
            continue
        
        x, y = int(kp[0] * w), int(kp[1] * h)
        color = get_keypoint_color(i)
        cv2.circle(frame, (x, y), circle_radius, color, -1)
        cv2.circle(frame, (x, y), circle_radius + 1, (255, 255, 255), 1)
    
    return frame


def generate_pose_video(video_path, keypoints_path, output_path, skip_frames=1):
    """Generate a video with pose skeleton overlay."""
    keypoints = np.load(keypoints_path)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {video_path}")
        return False
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    logger.info(f"Generating pose video: {output_path}")
    logger.info(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    frame_idx = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        if frame_idx < len(keypoints):
            kp = keypoints[frame_idx]
            frame = draw_skeleton(frame, kp)
            
            # Add frame number
            cv2.putText(frame, f"Frame: {frame_idx}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        out.write(frame)
        frame_idx += 1
        
        # Skip frames if needed
        if skip_frames > 1:
            for _ in range(skip_frames - 1):
                cap.read()
        
        if frame_idx % 100 == 0:
            logger.info(f"Processed {frame_idx}/{total_frames} frames")
    
    cap.release()
    out.release()
    logger.info(f"Generated: {output_path}")
    return True


def generate_clip_preview(clip_dir, original_video, output_path, skip_frames=1):
    """Generate a preview video for a clip."""
    clip_path = Path(clip_dir)
    
    # Load clip metadata
    with open(clip_path / "meta.json") as f:
        meta = json.load(f)
    
    # Load motion data
    motion = np.load(clip_path / "motion.npz")
    keypoints = motion['kp']  # (L, 33, 3)
    
    # Load original video metadata
    cap = cv2.VideoCapture(original_video)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {original_video}")
        return False
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = meta['fps']
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Seek to start frame
    start_frame = meta['start_frame']
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    logger.info(f"Generating clip preview: {output_path}")
    logger.info(f"Clip: {meta['clip_id']}, Frames: {start_frame}-{meta['end_frame']}")
    
    clip_idx = 0
    while clip_idx < len(keypoints) and cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        kp = keypoints[clip_idx]
        frame = draw_skeleton(frame, kp)
        
        # Add clip info overlay
        info_text = [
            f"Clip: {meta['clip_id']}",
            f"Frame: {start_frame + clip_idx}",
            f"Conf: {meta['quality']['mean_conf']:.3f}"
        ]
        
        for i, text in enumerate(info_text):
            cv2.putText(frame, text, (10, 30 + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        out.write(frame)
        clip_idx += 1
        
        # Skip frames in original video
        if skip_frames > 1:
            for _ in range(skip_frames - 1):
                cap.read()
        
        if clip_idx % 50 == 0:
            logger.info(f"Processed {clip_idx}/{len(keypoints)} frames")
    
    cap.release()
    out.release()
    logger.info(f"Generated: {output_path}")
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualization tools for pose data')
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Pose video command
    pose_parser = subparsers.add_parser('pose-video', help='Generate pose overlay video')
    pose_parser.add_argument('video', help='Original video path')
    pose_parser.add_argument('keypoints', help='Keypoints .npy file')
    pose_parser.add_argument('-o', '--output', required=True, help='Output video path')
    pose_parser.add_argument('--skip', type=int, default=1, help='Skip frames')
    
    # Clip preview command
    clip_parser = subparsers.add_parser('clip-preview', help='Generate clip preview')
    clip_parser.add_argument('clip_dir', help='Clip directory')
    clip_parser.add_argument('video', help='Original video path')
    clip_parser.add_argument('-o', '--output', required=True, help='Output video path')
    
    args = parser.parse_args()
    
    if args.command == 'pose-video':
        generate_pose_video(args.video, args.keypoints, args.output, args.skip)
    elif args.command == 'clip-preview':
        generate_clip_preview(args.clip_dir, args.video, args.output)

