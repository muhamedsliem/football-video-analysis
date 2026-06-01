import sys
sys.path.append("../")
from utils import get_center_bbox,get_measure_distance

class PlayerBallAssigner:
    def __init__(self):
        self.max_player_ball_distance=70
    def get_player_assigner(self,players,ball_bbox):
        ball_position=get_center_bbox(ball_bbox)
        min_distance=9999
        player_assign=-1
        for player_id , player_info in players.items():
            player_bbox=player_info["bbox"]
            left_distance=get_measure_distance(p1=(player_bbox[0],player_bbox[-1]),
                                             p2=ball_position)
            right_distance=get_measure_distance(p1=(player_bbox[2],player_bbox[-1]),
                                             p2=ball_position)
            distance=min(left_distance,right_distance)
            if distance < self.max_player_ball_distance:
                if distance<min_distance:
                    min_distance=distance
                    player_assign=player_id
        return player_assign            

