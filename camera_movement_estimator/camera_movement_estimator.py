import pickle
import cv2
import numpy as np
import os
import sys
sys.path.append("../")
from utils import get_measure_distance, measure_xy_distance
####################################################################
class CameraMovementEstimator:
    def __init__(self, frame):
        # Minimum movement threshold to consider as camera motion
        self.min_camera_movement = 5

        # Lucas-Kanade optical flow parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Create mask to focus feature detection on specific regions (edges of frame)
        first_frame_grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask_features = np.zeros_like(first_frame_grayscale)
        mask_features[:, 0:20] = 1          # Left edge region
        mask_features[:, 900:1050] = 1      # Right edge region
        
        # Shi-Tomasi corner detection parameters
        self.features = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=3,
            blockSize=7,
            mask=mask_features
        )
        
    def add_adjust_position_tracks(self, tracks, camera_movement_per_frame):
        # Adjust object positions by subtracting camera movement
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info["position"]
                    camera_movement = camera_movement_per_frame[frame_num]
                    position_adjusted = (
                        position[0] - camera_movement[0],
                        position[1] - camera_movement[1]
                    )
                    tracks[object][frame_num][track_id]["position_adjusted"] = position_adjusted

    def get_camera_movement(self, frames, read_from_stubs, stub_path):
        # Load cached camera movement if available
        if read_from_stubs and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                return pickle.load(f)
        
        # Initialize camera movement array
        camera_movement = [[0, 0]] * len(frames)
        
        # Extract features from first frame
        old_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        old_features = cv2.goodFeaturesToTrack(old_gray, **self.features)

        # Calculate camera movement for each subsequent frame
        for frame_num in range(1, len(frames)):
            frame_gray = cv2.cvtColor(frames[frame_num], cv2.COLOR_BGR2GRAY)
            
            # Compute optical flow between frames
            new_features, _, _ = cv2.calcOpticalFlowPyrLK(
                old_gray, frame_gray, old_features, None, **self.lk_params
            )
            
            max_distance = 0
            camera_movement_x, camera_movement_y = 0, 0

            # Find the feature pair with maximum movement
            for i, (new, old) in enumerate(zip(new_features, old_features)):
                new_features_point = new.ravel()
                old_features_point = old.ravel()

                distance = get_measure_distance(new_features_point, old_features_point)
                if distance > max_distance:
                    max_distance = distance
                    camera_movement_x, camera_movement_y = measure_xy_distance(
                        old_features_point, new_features_point
                    )
            
            # Apply movement if above threshold, then re-detect features
            if max_distance > self.min_camera_movement:
                camera_movement[frame_num] = [camera_movement_x, camera_movement_y]
                old_features = cv2.goodFeaturesToTrack(frame_gray, **self.features)
            
            old_gray = frame_gray.copy()
        
        # Cache results
        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(camera_movement, f)
        
        return camera_movement
    
    def draw_camera_movement(self, frames, camera_movement_per_frame):
        # Draw camera movement values on each frame
        output_frames = []
        
        for frame_num, frame in enumerate(frames):
            overlay = frame.copy()
            
            # Draw semi-transparent white background for text
            cv2.rectangle(img=overlay, pt1=(0, 0), pt2=(500, 100), color=(255, 255, 255), thickness=-1)
            alpha = 0.6
            cv2.addWeighted(src1=overlay, alpha=alpha, src2=frame, beta=1-alpha, gamma=0, dst=frame)
            
            # Display X and Y camera movement
            x_movement, y_movement = camera_movement_per_frame[frame_num]
            frame = cv2.putText(
                img=frame,
                text=f"Camera Movement X :{x_movement:.2f}",
                org=(10, 30),
                fontFace=cv2.FONT_HERSHEY_COMPLEX,
                color=(0, 0, 0),
                fontScale=0.6,
                thickness=2
            )
            frame = cv2.putText(
                img=frame,
                text=f"Camera Movement Y :{y_movement:.2f}",
                org=(10, 60),
                fontFace=cv2.FONT_HERSHEY_COMPLEX,
                color=(0, 0, 0),
                fontScale=0.6,
                thickness=2
            )
            output_frames.append(frame)
        
        return output_frames