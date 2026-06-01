import numpy as np
import cv2
class ViewTransformer:
    def __init__(self):
        court_width=105
        court_lenght=23.23

        self.pixels_verticies=np.array([
             [110,1035],
             [265,275],
             [910,260],
             [1640,915]   
        ])

        self.target_verticies=np.array([
            [0,court_width],
            [0,0],
            [court_lenght,0],
            [court_lenght,court_width]
        ])

        self.pixels_verticies=self.pixels_verticies.astype(np.float32)
        self.target_verticies=self.target_verticies.astype(np.float32)

        self.prespective_transformer=cv2.getPerspectiveTransform(self.pixels_verticies,
                                                                 self.target_verticies)
    def transformed_points(self,points):
        p=(int(points[0]),int(points[1]))
        is_inside=cv2.pointPolygonTest(self.pixels_verticies,p,False)
        if not is_inside:
            return None
        reshaped_points=points.reshape(-1,1,2).astype(np.float32)
        transformed_points=cv2.perspectiveTransform(reshaped_points,
                                                    self.prespective_transformer)
        return transformed_points.reshape(-1,2)
    def add_transformed_position_to_tracks(self,tracks):
        for obiect,object_tracks in tracks.items():
            for frame_num,track in enumerate(object_tracks):
                for track_id,track_info in track.items():
                    position=track_info["position_adjusted"]
                    position=np.array(position)
                    position_transformed=self.transformed_points(position)
                    if position_transformed is not None:
                        position_transformed=position_transformed.squeeze().tolist()
                    tracks[obiect][frame_num][track_id]["position_transformed"]=position_transformed
