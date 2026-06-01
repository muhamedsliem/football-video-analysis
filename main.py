import numpy as np
from utils import read_video,save_video
from tracks import Tracks
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_astimator import SpeedAndDistance_Estimator
#################################################
def main ():
    #read_videos
    video_frames=read_video("input_videos/football_clip1.mp4")
    ########################################################
    #tracks ball,player and referee
    tracker=Tracks(model_path="models/best.pt")
    track=tracker.tracks(video_frames=video_frames,
                         read_from_stub=True,
                        stub_path="stubs/track_stub.pkl")
    ########################################################
    #interpolate ball
    track["ball"]=tracker.interpolate_ball_position(track["ball"])
    #get object positions
    tracker.get_ball_position(tracks=track)

    ########################################################
    #team assigner
    team_assigner=TeamAssigner()
    team_assigner.assign_team_color(frame=video_frames[0],
                                    player_tracks=track["players"][0])
    for frame_num,player_track in enumerate(track["players"]):
        for player_id,player_info in player_track.items():
            team=team_assigner.get_player_team(frame=video_frames[frame_num],
                                      player_bbox=player_info["bbox"],
                                      player_id=player_id)
            track["players"][frame_num][player_id]["team"]=team
            track["players"][frame_num][player_id]["team_color"]=team_assigner.team_colors[team]

    ########################################################
    # player assigner
    team_control=[]
    player_assigner=PlayerBallAssigner()
    for frame_num,player in enumerate(track["players"]):
        ball_bbox=track["ball"][frame_num][1]["bbox"]
        assigned_player=player_assigner.get_player_assigner(players=player,
                                                            ball_bbox=ball_bbox)
        if assigned_player!=-1:
            track["players"][frame_num][assigned_player]["has_ball"]=True
            team_control.append(track["players"][frame_num][assigned_player]["team"])
        else:
             team_control.append(team_control[-1])
    team_control=np.array(team_control)      
    #######################################################################
    #camera movement
    camera_movement_estimator=CameraMovementEstimator(video_frames[0])
    camera_movement_per_frames=camera_movement_estimator.get_camera_movement(frames=video_frames,
                                                                             read_from_stubs=True,
                                                                             stub_path="stubs/camera_movement.pkl")
    camera_movement_estimator.add_adjust_position_tracks(track,
                                                         camera_movement_per_frames)
    ############################################################################
    # view transformer
    view_transformer=ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(track)
    ############################################################################
    #draw tracks 
    output_videos=tracker.draw_annotation(frames=video_frames,
                                          tracks=track,ball_control=team_control)
    #############################################################################
    #speed and distance estimator
    speed_and_distance_estiamtor=SpeedAndDistance_Estimator()
    speed_and_distance_estiamtor.add_speed_and_distance_to_tracks(track)

    ##############################################################################
    #draw camera movement
    output_videos=camera_movement_estimator.draw_camera_movement(frames=output_videos,
                                                                 camera_movment_per_frame=camera_movement_per_frames)
    ##############################################################################
    #draw speed and disrance 
    speed_and_distance_estiamtor.draw_speed_and_distance(output_videos,track)
    #save video
    output_videos=save_video(output_videos,
                             "output_videos/output_video.mp4")


if __name__=="__main__":
    main()
