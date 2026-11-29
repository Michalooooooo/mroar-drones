from pathlib import Path
import cv2
import numpy as np

from src.camera import load_cameras
from src.drone import load_drones

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "S1"
CSV_DIR = DATA_DIR / "CSV"

CAMERA_CSV = CSV_DIR / "camera_data.csv"
DRONE1_CSV = CSV_DIR / "dron1_pos.csv"
DRONE2_CSV = CSV_DIR / "dron2_pos.csv"

TILE_W = 960
TILE_H = 540


def draw_legend(img):
    cv2.circle(img, (30, 82), 7, (0, 255, 0), -1)
    cv2.putText(img, "dron 1", (46, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.circle(img, (30, 114), 7, (0, 165, 255), -1)
    cv2.putText(
        img, "dron 2", (46, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2
    )


def build_grid_2x2(frames, cam_order, tile_w=TILE_W, tile_h=TILE_H):
    tiles = []
    for cam_id in cam_order:
        img = frames.get(cam_id)
        if img is None:
            img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        tiles.append(img)

    while len(tiles) < 4:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    top_row = cv2.hconcat([tiles[0], tiles[1]])
    bottom_row = cv2.hconcat([tiles[2], tiles[3]])
    return cv2.vconcat([top_row, bottom_row])


def main():
    cameras = load_cameras(CAMERA_CSV)
    drones = load_drones(DRONE1_CSV, DRONE2_CSV)
    cam_order = list(cameras.keys())

    captures = {}
    for cam_id in cam_order:
        video_path = DATA_DIR / f"{cam_id}.avi"
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Nie udalo sie otworzyc pliku wideo: {video_path}")
        captures[cam_id] = cap

    win_name = "Wszystkie kamery - rzutowanie pozycji dronow"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, TILE_W * 2, TILE_H * 2)

    frame_idx = 0
    while True:
        frames = {}
        all_ok = True

        for cam_id, cap in captures.items():
            ret, frame = cap.read()
            if not ret:
                all_ok = False
                break
            frames[cam_id] = frame

        if not all_ok:
            break

        for drone in drones:
            drone.update_position(frame_idx)

        grid_frames = {}
        for cam_id, cam in cameras.items():
            vis = cv2.resize(
                frames[cam_id], (cam.width, cam.height), interpolation=cv2.INTER_LINEAR
            )

            for drone in drones:
                pts_2d = cam.project_points([drone.position])
                u = int(round(pts_2d[0][0][0]))
                v = int(round(pts_2d[0][0][1]))
                color = (0, 255, 0) if drone.drone_id == 1 else (0, 165, 255)

                cv2.circle(vis, (u, v), 9, color, 2)
                cv2.circle(vis, (u, v), 2, color, -1)

            cv2.putText(
                vis,
                cam_id,
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )
            draw_legend(vis)
            grid_frames[cam_id] = vis

        grid = build_grid_2x2(grid_frames, cam_order)
        cv2.imshow(win_name, grid)

        key = cv2.waitKey(25) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            cv2.waitKey(0)

        frame_idx += 1

    for cap in captures.values():
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()