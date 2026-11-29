from pathlib import Path
import cv2

from src.camera import load_cameras
from src.drone import load_drones

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "S1"
CSV_DIR = DATA_DIR / "CSV"

CAMERA_CSV = CSV_DIR / "camera_data.csv"
DRONE1_CSV = CSV_DIR / "dron1_pos.csv"
DRONE2_CSV = CSV_DIR / "dron2_pos.csv"

CAM_NAME = "cam_1"
WIN_W = 1920
WIN_H = 1080


def main():
    cameras = load_cameras(CAMERA_CSV)
    drones = load_drones(DRONE1_CSV, DRONE2_CSV)

    cam = cameras[CAM_NAME]
    video_path = DATA_DIR / f"{CAM_NAME}.avi"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nie udalo sie otworzyc pliku wideo: {video_path}")

    win_name = "Rzutowanie pozycji dronow"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, WIN_W, WIN_H)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        vis = cv2.resize(frame, (cam.width, cam.height), interpolation=cv2.INTER_LINEAR)

        for drone in drones:
            drone.update_position(frame_idx)
            pts_2d = cam.project_points([drone.position])
            u = int(round(pts_2d[0][0][0]))
            v = int(round(pts_2d[0][0][1]))
            color = (0, 255, 0) if drone.drone_id == 1 else (0, 165, 255)

            cv2.circle(vis, (u, v), 9, color, 2)
            cv2.circle(vis, (u, v), 2, color, -1)

        cv2.circle(vis, (30, 32), 7, (0, 255, 0), -1)
        cv2.putText(vis, "dron 1", (46, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.circle(vis, (30, 64), 7, (0, 165, 255), -1)
        cv2.putText(vis, "dron 2", (46, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        cv2.imshow(win_name, vis)

        key = cv2.waitKey(25) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            cv2.waitKey(0)

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()