# Dance Dataset Schema

## Directory Structure

```
dance_dataset/
  raw_videos/
    0001_xxx.mp4      # Original videos (never modify)
    0002_xxx.mp4

  processed_videos/
    0001_clean_1280x720_30fps.mp4
    0002_clean_1280x720_30fps.mp4

  pose/
    0001/
      keypoints_33_xyz.npy   # (T, 33, 3) - raw pose sequence
      confidence_33.npy      # (T, 33) - confidence scores
      meta.json              # Extraction metadata
      preview_pose.mp4       # Pose overlay video
    0002/
      ...

  clips/
    0001/
      clip_0001_0000_0239/
        motion.npz           # kp, conf, vel, root arrays
        meta.json            # Clip metadata
        preview.mp4          # Clip preview
      clip_0001_0240_0479/
        ...
```

## File Formats

### 1. Pose Data: `pose/{id}/keypoints_33_xyz.npy`

**Shape:** `(T, 33, 3)` where:
- `T`: number of frames
- `33`: MediaPipe pose keypoints
- `3`: x, y, z coordinates (normalized 0-1)

### 2. Confidence: `pose/{id}/confidence_33.npy`

**Shape:** `(T, 33)` - confidence score [0, 1] for each keypoint

### 3. Pose Metadata: `pose/{id}/meta.json`

```json
{
  "video_id": "0001",
  "source_video": "raw_videos/0001_xxx.mp4",
  "processed_video": "processed_videos/0001_clean_1280x720_30fps.mp4",
  "fps": 30,
  "resolution": [1280, 720],
  "pose_model": "mediapipe_pose",
  "keypoint_layout": "mediapipe_33",
  "coord_system": "normalized_image_xyz",
  "total_frames": 1500,
  "notes": "single-person, fixed camera"
}
```

### 4. Clip Motion Data: `clips/{id}/{clip_id}/motion.npz`

Contains:
- `kp`: `(L, 33, 3)` - keypoints for clip length L
- `conf`: `(L, 33)` - confidence values
- `vel`: `(L, 33, 3)` - velocity (first-order difference)
- `root`: `(L, 3)` - hip center trajectory

### 5. Clip Metadata: `clips/{id}/{clip_id}/meta.json`

```json
{
  "video_id": "0001",
  "clip_id": "clip_0001_0000_0239",
  "start_frame": 0,
  "end_frame": 239,
  "fps": 30,
  "duration_sec": 8.0,
  "quality": {
    "mean_conf": 0.85,
    "missing_ratio": 0.01,
    "foot_out_of_frame_ratio": 0.05
  },
  "tags": ["dance", "solo", "clean"]
}
```

## Keypoint Index Mapping (MediaPipe Pose 33-point)

| Index | Name | Description |
|-------|------|-------------|
| 0 | NOSE | Nose tip |
| 1 | LEFT_EYE_INNER | Left eye inner corner |
| 2 | LEFT_EYE | Left eye |
| 3 | LEFT_EYE_OUTER | Left eye outer corner |
| 4 | RIGHT_EYE_INNER | Right eye inner corner |
| 5 | RIGHT_EYE | Right eye |
| 6 | RIGHT_EYE_OUTER | Right eye outer corner |
| 7 | LEFT_EAR | Left ear |
| 8 | RIGHT_EAR | Right ear |
| 9 | MOUTH_LEFT | Left mouth corner |
| 10 | MOUTH_RIGHT | Right mouth corner |
| 11 | LEFT_SHOULDER | Left shoulder |
| 12 | RIGHT_SHOULDER | Right shoulder |
| 13 | LEFT_ELBOW | Left elbow |
| 14 | RIGHT_ELBOW | Right elbow |
| 15 | LEFT_WRIST | Left wrist |
| 16 | RIGHT_WRIST | Right wrist |
| 17 | LEFT_PINKY | Left pinky |
| 18 | RIGHT_PINKY | Right pinky |
| 19 | LEFT_INDEX | Left index finger |
| 20 | RIGHT_INDEX | Right index finger |
| 21 | LEFT_THUMB | Left thumb |
| 22 | RIGHT_THUMB | Right thumb |
| 23 | LEFT_HIP | Left hip (used for root) |
| 24 | RIGHT_HIP | Right hip (used for root) |
| 25 | LEFT_KNEE | Left knee |
| 26 | RIGHT_KNEE | Right knee |
| 27 | LEFT_ANKLE | Left ankle |
| 28 | RIGHT_ANKLE | Right ankle |
| 29 | LEFT_HEEL | Left heel |
| 30 | RIGHT_HEEL | Right heel |
| 31 | LEFT_FOOT_INDEX | Left foot index |
| 32 | RIGHT_FOOT_INDEX | Right foot index |

## Root (Hip Center) Computation

Root is computed as the midpoint of left and right hip:
```
root = (LEFT_HIP + RIGHT_HIP) / 2
```

This provides a stable reference point for:
- Robot retargeting
- Motion normalization
- Translation-invariant comparison

