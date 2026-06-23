"""Real-time hand capture using MediaPipe Hands.

Captures 21-keypoint hand trajectories from webcam, with optional
object pose recording. Output is directly compatible with TopoRetarget.

Requirements:
    pip install mediapipe opencv-python

Usage:
    # Record from webcam, save to file
    python -m toporetarget.utils.capture --output demo.npz --duration 10

    # Record with object pose (manual 6-DOF input)
    python -m toporetarget.utils.capture --output demo.npz --object

    # Preview only (no save)
    python -m toporetarget.utils.capture --preview

    # Use as library:
    from toporetarget.utils.capture import HandCapture
    cap = HandCapture()
    keypoints, obj_poses = cap.record(duration=10)
"""

import numpy as np
import json
import time
from typing import Optional, Tuple, List, Callable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CaptureConfig:
    """Capture configuration."""
    camera_id: int = 0
    resolution: Tuple[int, int] = (640, 480)
    max_hands: int = 1          # 1 = single hand (right only)
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.5
    fps_target: int = 30
    # MediaPipe world coordinates → meters. Default is normalized [0,1].
    # Set scale to convert to metric (approximate hand size ~0.19m)
    coord_scale: float = 1.0
    coord_flip_y: bool = True  # MediaPipe y is inverted in image coords


@dataclass
class CaptureResult:
    """Result of a capture session."""
    keypoints: np.ndarray      # (N, 21, 3) - MediaPipe keypoint trajectories
    obj_poses: Optional[np.ndarray] = None  # (N, 7) - [x,y,z, qw,qx,qy,qz]
    timestamps: Optional[np.ndarray] = None  # (N,) - relative timestamps (s)
    fps: float = 0.0
    n_frames: int = 0
    duration: float = 0.0


class HandCapture:
    """MediaPipe-based hand keypoint capture.

    Captures 21-keypoint hand trajectories from webcam.
    Optionally records object pose alongside.
    """

    def __init__(self, config: CaptureConfig = None):
        self.config = config or CaptureConfig()
        self._mp_hands = None
        self._cap = None

    def _init_mediapipe(self):
        """Lazy init MediaPipe."""
        try:
            import mediapipe as mp
        except ImportError:
            raise ImportError(
                "mediapipe is required for capture. "
                "Install with: pip install mediapipe opencv-python"
            )

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.config.max_hands,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def _init_camera(self):
        """Open camera."""
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "opencv-python is required for capture. "
                "Install with: pip install opencv-python"
            )

        self._cap = cv2.VideoCapture(self.config.camera_id)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resolution[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resolution[1])

    def _close(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()
        if self._hands:
            self._hands.close()

    def _landmark_to_array(self, landmark_list) -> np.ndarray:
        """Convert MediaPipe landmark list to (21, 3) array."""
        kp = np.zeros((21, 3))
        for i, lm in enumerate(landmark_list.landmark):
            kp[i] = [lm.x, lm.y, lm.z]
        # Scale
        kp *= self.config.coord_scale
        # Flip y if needed (image coords vs world coords)
        if self.config.coord_flip_y:
            kp[:, 1] = -kp[:, 1]
        return kp

    def get_single_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame and return keypoints.

        Returns:
            (21, 3) keypoints or None if no hand detected.
        """
        import cv2

        if self._cap is None:
            self._init_camera()
        if self._mp_hands is None:
            self._init_mediapipe()

        ret, frame = self._cap.read()
        if not ret:
            return None

        frame = cv2.flip(frame, 1)  # mirror
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None

        # Use first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]
        return self._landmark_to_array(hand_landmarks)

    def record(
        self,
        duration: float = 10.0,
        output_path: str = None,
        callback: Callable = None,
        object_pose_fn: Callable = None,
    ) -> CaptureResult:
        """Record hand trajectory for a given duration.

        Args:
            duration: Recording duration in seconds.
            output_path: If provided, save result as .npz.
            callback: Optional callback(keypoints_frame, frame_idx) for visualization.
            object_pose_fn: Optional callable() -> (3,) pos + (4,) quat for each frame.

        Returns:
            CaptureResult with keypoints and optional object poses.
        """
        import cv2

        self._init_camera()
        self._init_mediapipe()

        keypoints_list = []
        timestamps = []
        obj_poses_list = [] if object_pose_fn else None

        start_time = time.time()
        frame_dt = 1.0 / self.config.fps_target
        next_frame_time = start_time

        frame_idx = 0
        last_valid_kp = None

        print(f"Recording... (duration={duration}s, press Ctrl+C to stop early)")
        print(f"Show your hand in front of the camera.")

        try:
            while True:
                now = time.time()
                elapsed = now - start_time
                if elapsed >= duration:
                    break

                if now < next_frame_time:
                    time.sleep(max(0, next_frame_time - now - 0.001))
                    continue

                next_frame_time += frame_dt

                ret, frame = self._cap.read()
                if not ret:
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self._hands.process(rgb)

                if results.multi_hand_landmarks:
                    kp = self._landmark_to_array(results.multi_hand_landmarks[0])
                    keypoints_list.append(kp)
                    timestamps.append(elapsed)
                    last_valid_kp = kp

                    # Draw landmarks for preview
                    self._mp_hands.draw_landmarks(frame, results.multi_hand_landmarks[0],
                                                   self._mp_hands.HAND_CONNECTIONS)

                    # Object pose
                    if object_pose_fn:
                        obj_poses_list.append(object_pose_fn())

                    if callback:
                        callback(kp, frame_idx)
                else:
                    # No hand detected — keep last valid frame or skip
                    if last_valid_kp is not None:
                        keypoints_list.append(last_valid_kp.copy())
                        timestamps.append(elapsed)
                        if object_pose_fn:
                            obj_poses_list.append(object_pose_fn())

                # FPS counter
                fps_text = f"Frame {frame_idx} | Time {elapsed:.1f}/{duration:.1f}s | " \
                           f"KP: {len(keypoints_list)}"
                cv2.putText(frame, fps_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow('Hand Capture', frame)
                cv2.waitKey(1)

                frame_idx += 1

        except KeyboardInterrupt:
            print(f"\nStopped early at {elapsed:.1f}s")

        cv2.destroyAllWindows()

        if len(keypoints_list) == 0:
            print("No hand detected during recording!")
            return CaptureResult(keypoints=np.zeros((0, 21, 3)))

        keypoints = np.array(keypoints_list)
        timestamps_arr = np.array(timestamps)

        # Compute actual FPS
        dt = np.diff(timestamps_arr)
        actual_fps = 1.0 / np.median(dt) if len(dt) > 0 else 0

        result = CaptureResult(
            keypoints=keypoints,
            obj_poses=np.array(obj_poses_list) if obj_poses_list else None,
            timestamps=timestamps_arr,
            fps=actual_fps,
            n_frames=len(keypoints_list),
            duration=timestamps_arr[-1] - timestamps_arr[0],
        )

        print(f"\nCaptured: {result.n_frames} frames, {result.fps:.1f} FPS, "
              f"{result.duration:.2f}s")

        if output_path:
            self._save(result, output_path)

        self._close()
        return result

    def preview(self):
        """Open camera preview with MediaPipe overlay (no recording)."""
        import cv2

        self._init_camera()
        self._init_mediapipe()

        print("Preview mode — press 'q' to quit")

        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self._mp_hands.draw_landmarks(
                        frame, hand_landmarks, self._mp_hands.HAND_CONNECTIONS
                    )
                    kp = self._landmark_to_array(hand_landmarks)
                    cv2.putText(frame, f"KP: {kp.shape}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow('Hand Capture Preview', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()
        self._close()

    @staticmethod
    def _save(result: CaptureResult, path: str):
        """Save capture result to file."""
        path = Path(path)
        save_dict = {
            'keypoints': result.keypoints,
            'timestamps': result.timestamps,
            'fps': result.fps,
            'n_frames': result.n_frames,
            'duration': result.duration,
        }
        if result.obj_poses is not None:
            save_dict['obj_poses'] = result.obj_poses

        if path.suffix == '.npz':
            np.savez(path, **save_dict)
        elif path.suffix == '.npy':
            np.save(path, result.keypoints)
        else:
            # Default to npz
            np.savez(path.with_suffix('.npz'), **save_dict)
            path = path.with_suffix('.npz')

        print(f"Saved to {path}")
        print(f"  keypoints: {result.keypoints.shape}")
        if result.obj_poses is not None:
            print(f"  obj_poses: {result.obj_poses.shape}")

    @staticmethod
    def load(path: str) -> CaptureResult:
        """Load capture result from .npz file."""
        data = np.load(path, allow_pickle=True)
        return CaptureResult(
            keypoints=data['keypoints'],
            obj_poses=data.get('obj_poses', None),
            timestamps=data.get('timestamps', None),
            fps=float(data.get('fps', 0)),
            n_frames=int(data.get('n_frames', len(data['keypoints']))),
            duration=float(data.get('duration', 0)),
        )


def _cli_main():
    """CLI entry point: python -m toporetarget.utils.capture"""
    import argparse

    parser = argparse.ArgumentParser(description='Hand Capture Tool')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output file path (.npz)')
    parser.add_argument('--duration', '-d', type=float, default=10.0,
                        help='Recording duration in seconds')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera device ID')
    parser.add_argument('--fps', type=int, default=30,
                        help='Target FPS')
    parser.add_argument('--scale', type=float, default=1.0,
                        help='Coordinate scale factor')
    parser.add_argument('--preview', action='store_true',
                        help='Preview only (no recording)')
    parser.add_argument('--flip-y', action='store_true', default=True,
                        help='Flip Y axis (MediaPipe default)')
    parser.add_argument('--no-flip-y', dest='flip_y', action='store_false',
                        help='Do not flip Y axis')
    args = parser.parse_args()

    config = CaptureConfig(
        camera_id=args.camera,
        fps_target=args.fps,
        coord_scale=args.scale,
        coord_flip_y=args.flip_y,
    )
    cap = HandCapture(config)

    if args.preview:
        cap.preview()
    else:
        cap.record(duration=args.duration, output_path=args.output)


if __name__ == '__main__':
    _cli_main()
