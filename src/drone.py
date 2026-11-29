import cv2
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

    def get_bbox_corners_3d(self, position=None):
        pos = self.position if position is None else np.asarray(position, dtype=np.float64)
        half_l = self.length / 2.0
        half_h = self.height / 2.0
        x, y, z = pos

        return np.array(
            [
                [x - half_l, y, z - half_h],
                [x + half_l, y, z - half_h],
                [x + half_l, y, z + half_h],
                [x - half_l, y, z + half_h],
            ],
            dtype=np.float32,
        )

    def get_projected_bbox(self, camera, image_shape=None, position=None):
        corners_3d = self.get_bbox_corners_3d(position=position)
        proj_corners = camera.project_points(corners_3d).reshape(-1, 2)

        xs = np.round(proj_corners[:, 0]).astype(int)
        ys = np.round(proj_corners[:, 1]).astype(int)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        if image_shape is not None:
            h, w = image_shape[:2]
            x_min = max(0, min(w - 1, x_min))
            y_min = max(0, min(h - 1, y_min))
            x_max = max(0, min(w - 1, x_max))
            y_max = max(0, min(h - 1, y_max))

        return x_min, y_min, x_max, y_max

    def evaluate_motion_coverage(self, fg_mask, camera, position=None):
        x_min, y_min, x_max, y_max = self.get_projected_bbox(
            camera, image_shape=fg_mask.shape, position=position
        )
        if x_max <= x_min or y_max <= y_min:
            return 0.0

        roi = fg_mask[y_min:y_max, x_min:x_max]
        white_pixels = int(np.count_nonzero(roi > 0))
        total_pixels = int(roi.size)
        return (white_pixels / float(total_pixels)) if total_pixels > 0 else 0.0

    def draw_on_image(self, image, camera, color=(0, 255, 0), coverage=None):
        x_min, y_min, x_max, y_max = self.get_projected_bbox(camera, image_shape=image.shape)

        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 3)

        center_proj = camera.project_points([self.position]).reshape(-1, 2)[0]
        u = int(round(center_proj[0]))
        v = int(round(center_proj[1]))
        cv2.circle(image, (u, v), 6, color, -1)

        label = (
            f"ID {self.drone_id}: "
            f"({self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f})"
        )
        if coverage is not None:
            label += f" | MOG2: {coverage * 100:.1f}%"

        font_scale = 0.95
        thickness = 2
        (_, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        text_y = y_min - 12 if y_min - 12 > text_h + 10 else y_max + text_h + 12

        cv2.putText(
            image,
            label,
            (x_min, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness + 3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            label,
            (x_min, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


def load_drones(drone1_csv, drone2_csv):
    df1 = pd.read_csv(drone1_csv, sep=";")
    df2 = pd.read_csv(drone2_csv, sep=";")
    return [
        Drone(drone_id=1, position_data=df1),
        Drone(drone_id=2, position_data=df2),
    ]