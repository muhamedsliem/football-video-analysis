from ultralytics import YOLO
import supervision as sv
import pickle
import os 
import cv2
import numpy as np 
import pandas as pd
import sys 
sys.path.append("../")
from utils import get_width_bbox, get_center_bbox, get_foot_position
####################################################################
class Tracks:
    
    def __init__(self, model_path):
        # Load YOLO model and initialize ByteTrack tracker
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack(
            lost_track_buffer=120,
            track_activation_threshold=0.25,
            minimum_matching_threshold=0.65,
            frame_rate=35,
            minimum_consecutive_frames=2
        )

###########################################################################        
    
    def get_ball_position(self, tracks):
        # Calculate position for each object (center for ball, foot position for players)
        for object, track_object in tracks.items():
            for frame_num, track in enumerate(track_object):
                for track_id, track_info in track.items():
                    bbox = track_info["bbox"]
                    if object == "ball":
                        position = get_center_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object][frame_num][track_id]["position"] = position        
#################################################################################
    
    def interpolate_ball_position(self, ball_position):
        # Fill missing ball detection frames using interpolation
        ball_position = [x.get(1, {}).get("bbox", []) for x in ball_position]
        ball_position_df = pd.DataFrame(ball_position, columns=["x1", "y1", "x2", "y2"])
        ball_position_df = ball_position_df.interpolate()
        ball_position_df = ball_position_df.bfill()
        ball_position = [{1: {"bbox": x}} for x in ball_position_df.to_numpy().tolist()]
        return ball_position
###################################################################################
    
    def detector(self, video_frames):
        # Run YOLO detection in batches
        detections_frames = []
        batch_size = 20
        for i in range(0, len(video_frames), batch_size):
            batch_train = video_frames[i:i + batch_size]
            detections = self.model.predict(batch_train, conf=0.2)
            detections_frames += detections
        return detections_frames
#################################################################################    
    
    def tracks(self, video_frames, read_from_stub=False, stub_path=None):
        # Load from cache if available, otherwise detect and track
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
            return tracks
        
        # Run detection on all frames
        detections = self.detector(video_frames)
        
        # Initialize track dictionaries
        tracks = {
            "players": [],
            "ball": [],
            "referees": []
        }
        
        # Process each frame's detections
        for frame_indx, detect in enumerate(detections):
            cls_names = detect.names
            cls_names_inv = {v: k for k, v in cls_names.items()}
            detection_sv = sv.Detections.from_ultralytics(detect)
            
            # Convert goalkeepers to players
            for object_indx, class_id in enumerate(detection_sv.class_id):
                if cls_names[class_id] == "goalkeeper":
                    detection_sv.class_id[object_indx] = cls_names_inv["player"]
            
            # Update tracker with current detections
            tracks_sv = self.tracker.update_with_detections(detection_sv)
            
            # Initialize empty dictionaries for this frame
            tracks["players"].append({})
            tracks["ball"].append({})
            tracks["referees"].append({})
            
            # Add tracked objects to respective categories
            for track in tracks_sv:
                bbox = track[0].tolist()
                cls = int(track[3])
                track_id = int(track[4])
                
                if cls == cls_names_inv["player"]:
                    tracks["players"][frame_indx][track_id] = {"bbox": bbox}
                if cls == cls_names_inv["referee"]:
                    tracks["referees"][frame_indx][track_id] = {"bbox": bbox}

            # Add ball detections
            for frame_detection in detection_sv:
                bbox = frame_detection[0].tolist()
                cls = int(frame_detection[3])
                if cls == cls_names_inv["ball"]:
                    tracks["ball"][frame_indx][1] = {"bbox": bbox}
        
        # Cache results if stub path provided
        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)
        return tracks            
##############################################################################
    
    def draw_ellipse(self, frame, bbox, color, track_id=None):
        # Draw elliptical shadow under player/referee
        y2 = int(bbox[3])
        x_center, _ = get_center_bbox(bbox=bbox)
        width = get_width_bbox(bbox=bbox)
        
        cv2.ellipse(
            img=frame,
            center=(x_center, y2),
            axes=(int(width), int(0.35 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=1,
            lineType=cv2.LINE_4
        )
    
        # Draw rectangle with track ID above the ellipse
        width_rectangle = 40
        height_rectangle = 20
        x1_rect = x_center - width_rectangle // 2
        x2_rect = x_center + width_rectangle // 2
        y1_rect = (y2 - height_rectangle // 2) + 15
        y2_rect = (y2 + height_rectangle // 2) + 15
        
        if track_id is not None:
            cv2.rectangle(
                img=frame,
                pt1=(x1_rect, y1_rect),
                pt2=(x2_rect, y2_rect),
                color=(255, 255, 255),
                thickness=-1
            )
            x_text = x1_rect + 12
            y_text = y1_rect + 15
            cv2.putText(
                img=frame,
                text=f"{track_id}",
                org=(int(x_text), int(y_text)),
                fontFace=cv2.FONT_HERSHEY_COMPLEX,
                fontScale=0.3,
                color=(0, 0, 0),
                thickness=2
            )
        return frame
################################################################################    
    
    def draw_triangle(self, frame, bbox, color):
        # Draw triangle above player to indicate ball possession
        y = bbox[1]
        x, _ = get_center_bbox(bbox=bbox)
        triangle_points = np.array([
            [x, y],
            [x - 10, y - 20],
            [x + 10, y - 20]
        ], dtype=np.int32)
        
        cv2.drawContours(image=frame, contours=[triangle_points], contourIdx=0, color=color, thickness=-1)
        cv2.drawContours(image=frame, contours=[triangle_points], contourIdx=0, color=(0, 0, 0), thickness=2)
        return frame
 ################################################################################   
    
    def draw_team_control(self, frame, frame_num, ball_control):
        # Display team ball control percentage overlay
        overlay = frame.copy()
        cv2.rectangle(img=frame, pt1=(1350, 850), pt2=(1900, 970), color=(255, 255, 255), thickness=-1)
        alpha = 0.4
        cv2.addWeighted(src1=overlay, alpha=alpha, src2=frame, beta=1 - alpha, gamma=0, dst=frame)
        
        # Calculate control percentages up to current frame
        team_ball_control_till_frame = ball_control[:frame_num + 1]
        team_1_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 1].shape[0]
        team_2_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 2].shape[0]

        team_1 = team_1_num_frames / (team_1_num_frames + team_2_num_frames)
        team_2 = team_2_num_frames / (team_1_num_frames + team_2_num_frames)

        # Draw text on frame
        cv2.putText(img=frame, text=f"Team 1 Ball Control {team_1 * 100:.2f}%", org=(1400, 900),
                    fontFace=cv2.FONT_HERSHEY_COMPLEX, fontScale=1, color=(0, 0, 0), thickness=2)
        cv2.putText(img=frame, text=f"Team 2 Ball Control {team_2 * 100:.2f}%", org=(1400, 950),
                    fontFace=cv2.FONT_HERSHEY_COMPLEX, fontScale=1, color=(0, 0, 0), thickness=2)
        return frame
#########################################################################################################
    
    def draw_annotation(self, frames, tracks, ball_control):
        # Annotate all frames with player/referee ellipses, ball triangles, and team control
        output_video = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]
            
            # Draw players with their team colors
            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))
                frame = self.draw_ellipse(frame=frame, bbox=player["bbox"], track_id=track_id, color=color)
                if player.get("has_ball", False):
                    frame = self.draw_triangle(frame=frame, bbox=player["bbox"], color=(0, 0, 255))

            # Draw referees
            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame=frame, bbox=referee["bbox"], color=(255, 255, 255))
            
            # Draw ball
            for track_id, ball in ball_dict.items():
                frame = self.draw_triangle(frame=frame, bbox=ball["bbox"], color=(0, 255, 0))
            
            # Add team control overlay
            frame = self.draw_team_control(frame=frame, frame_num=frame_num, ball_control=ball_control)
            output_video.append(frame)
        return output_video


