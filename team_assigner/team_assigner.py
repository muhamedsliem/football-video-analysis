from sklearn.cluster import KMeans

class TeamAssigner:
    def __init__(self):
        self.team_colors={}
        self.player_team_dict={}
    
    def get_clutersing_model(self,image):
        # reshape image in 2darray
        image2d=image.reshape(-1,3)
        #perform kmeans with 2 cluster
        kmeans=KMeans(n_clusters=2)
        kmeans.fit(image2d)
        return kmeans
    
    
    def get_palyer_color(self,frame,bbox):
        image=frame[int(bbox[1]):int(bbox[3]),int(bbox[0]):int(bbox[2])]
        top_half_image=image[0:int(image.shape[0]//2),:]
        kmeans=self.get_clutersing_model(top_half_image)
        # get the cluster label each pixel
        labels=kmeans.labels_
        #reshape the label image to image shape
        clusterd_image=labels.reshape(top_half_image.shape[0],top_half_image.shape[1])
        #get the player cluster
        corner_cluster=[clusterd_image[0,0],clusterd_image[0,-1],clusterd_image[-1,0],clusterd_image[-1,-1]]
        non_player_cluster=max(set(corner_cluster),key=corner_cluster.count)
        player_cluster=1-non_player_cluster
        player_color=kmeans.cluster_centers_[player_cluster]
        return player_color
    
    def assign_team_color(self,frame,player_tracks):
        player_colors=[]
        for _,player in player_tracks.items():
            bbox=player["bbox"]
            player_color=self.get_palyer_color(frame=frame,bbox=bbox)
            player_colors.append(player_color)
        kmeans=KMeans(n_clusters=2,n_init=15)
        kmeans.fit(player_colors)
        self.kmeans=kmeans
        self.team_colors[1]=kmeans.cluster_centers_[0]
        self.team_colors[2]=kmeans.cluster_centers_[1]
    def get_player_team(self,video_frames,player_bbox,player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        player_color=self.get_palyer_color(frame=video_frames,bbox=player_bbox)
        team_id=self.kmeans.predict(player_color.reshape(1,-1))[0]
        team_id+=1
        self.player_team_dict[player_id]=team_id
            
        return team_id
    

