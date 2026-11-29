import numpy as np
import pandas as pd

DRONE_LENGTH_M = 0.35
DRONE_HEIGHT_M = 0.15


class Drone:
    def __init__(self, drone_id, position_data, length=DRONE_LENGTH_M, height=DRONE_HEIGHT_M):
        self.drone_id = int(drone_id)
        self.position_data = position_data
        self.length = float(length)
        self.height = float(height)
        self.position = np.zeros(3, dtype=np.float64)
        self.update_position(0)

    def update_position(self, frame_idx):
        if self.position_data.empty:
            return self.position

        idx = min(max(int(frame_idx), 0), len(self.position_data) - 1)
        row = self.position_data.iloc[idx]
        self.position = np.array(
            [float(row["pos_x[m]"]), float(row["pos_y[m]"]), float(row["pos_z[m]"])],
            dtype=np.float64,
        )
        return self.position


def load_drones(drone1_csv, drone2_csv):
    df1 = pd.read_csv(drone1_csv, sep=";")
    df2 = pd.read_csv(drone2_csv, sep=";")
    return [
        Drone(drone_id=1, position_data=df1),
        Drone(drone_id=2, position_data=df2),
    ]