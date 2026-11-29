from pathlib import Path

from src.camera import load_cameras
from src.drone import load_drones

BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "data" / "S1" / "CSV"

CAMERA_CSV = CSV_DIR / "camera_data.csv"
DRONE1_CSV = CSV_DIR / "dron1_pos.csv"
DRONE2_CSV = CSV_DIR / "dron2_pos.csv"


def main():
    cameras = load_cameras(CAMERA_CSV)
    drones = load_drones(DRONE1_CSV, DRONE2_CSV)

    print(f"Wczytano kamer: {len(cameras)} -> {list(cameras.keys())}")
    for drone in drones:
        print(
            f"Dron {drone.drone_id}: probek={len(drone.position_data)}, "
            f"wymiary=({drone.length} m, {drone.height} m), start={drone.position}"
        )


if __name__ == "__main__":
    main()