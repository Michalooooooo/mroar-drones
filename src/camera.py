import cv2
import numpy as np
import pandas as pd

FOCAL_LENGTH_DEFAULT = 1156.3256


class Camera:
    def __init__(
        self,
        cam_id,
        rvec,
        tvec,
        focal_length=FOCAL_LENGTH_DEFAULT,
        cx=960.0,
        cy=540.0,
        width=1920,
        height=1080,
    ):
        self.cam_id = cam_id
        self.rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        self.tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        self.focal_length = float(focal_length)
        self.cx = float(cx)
        self.cy = float(cy)
        self.width = int(width)
        self.height = int(height)
        self.camera_matrix = np.array(
            [
                [self.focal_length, 0.0, self.cx],
                [0.0, self.focal_length, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def project_points(self, points):
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 3)
        projected, _ = cv2.projectPoints(
            pts, self.rvec, self.tvec, self.camera_matrix, None
        )
        return projected


def load_cameras(csv_path, focal_length=FOCAL_LENGTH_DEFAULT):
    df = pd.read_csv(csv_path, sep=";")
    cameras = {}

    for _, row in df.iterrows():
        cam_id = str(row["cam_name"]).strip()
        rvec = np.array(
            [
                float(row["cam_or_x[rad]"]),
                float(row["cam_or_y[rad]"]),
                float(row["cam_or_z[rad]"]),
            ],
            dtype=np.float64,
        ).reshape(3, 1)
        tvec = np.array(
            [
                float(row["cam_x[m]"]),
                float(row["cam_y[m]"]),
                float(row["cam_z[m]"]),
            ],
            dtype=np.float64,
        ).reshape(3, 1)

        width = int(row["width"])
        height = int(row["height"])

        cameras[cam_id] = Camera(
            cam_id=cam_id,
            rvec=rvec,
            tvec=tvec,
            focal_length=focal_length,
            cx=width / 2.0,
            cy=height / 2.0,
            width=width,
            height=height,
        )

    return cameras