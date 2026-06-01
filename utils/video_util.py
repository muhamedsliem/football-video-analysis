import cv2
import os

def read_video(video_path, skip_frames=1, resize=None):
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while True:
        try:
            ret, frame = cap.read()
        except SystemError:
            break
            
        if not ret or frame is None:
            break
        
        if frame_count % skip_frames == 0:  
            if resize:
                frame = cv2.resize(frame, resize)  
            frames.append(frame)
        
        frame_count += 1
    
    cap.release()
    return frames

def save_video(output_video_frames,output_video_path):
    
    if not os.path.exists(os.path.dirname(output_video_path)):
        os.mkdir(os.path.dirname(output_video_path))
    
    fourcc=cv2.VideoWriter_fourcc(*"mp4v")
    
    out=cv2.VideoWriter(output_video_path,
                        fourcc,
                        40.0,
                        (output_video_frames[0].shape[1],output_video_frames[0].shape[0]))    
    
    for frame in output_video_frames:
        out.write(frame)
    out.release()    
