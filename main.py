from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.camera import load_cameras
from src.drone import load_drones
from src.pso import PSOConfig, PSOOptimizer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "S1"
CSV_DIR = DATA_DIR / "CSV"

CAMERA_CSV = CSV_DIR / "camera_data.csv"
DRONE1_CSV = CSV_DIR / "dron1_pos.csv"
DRONE2_CSV = CSV_DIR / "dron2_pos.csv"

OUTPUT_ERROR_PLOT_PATH = BASE_DIR / "tracking_error_per_frame.png"

TILE_W = 960
TILE_H = 540


def extract_foreground_mask(frame, bg_subtractor, kernel):
    fg_mask = bg_subtractor.apply(frame)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    return fg_mask


def overlay_motion_mask(image, fg_mask):
    motion_overlay = np.zeros_like(image)
    motion_overlay[fg_mask > 0] = (255, 0, 255)
    return cv2.addWeighted(image, 1.0, motion_overlay, 0.35, 0)


def draw_legend(img):
    cv2.circle(img, (30, 82), 7, (0, 255, 0), -1)
    cv2.putText(img, "dron 1 (CSV)", (46, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.circle(img, (30, 114), 7, (0, 165, 255), -1)
    cv2.putText(
        img, "dron 2 (CSV)", (46, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2
    )

    cv2.rectangle(img, (23, 138), (37, 152), (255, 0, 255), -1)
    cv2.putText(
        img, "maska MOG2", (46, 151), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2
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


def print_error_summary(error_history, drone_ids):
    if not error_history["frames"]:
        print("Brak danych o błędach śledzenia do podsumowania.")
        return

    print("\n=== Podsumowanie błędów śledzenia PSO (w metrach) ===")
    for d_id in drone_ids:
        arr = np.asarray(error_history["per_drone"][d_id], dtype=float)
        print(
            f"Dron {d_id} -> średnia: {np.nanmean(arr):.4f} m | "
            f"odch. std.: {np.nanstd(arr):.4f} m"
        )

    mean_arr = np.asarray(error_history["mean_all_drones"], dtype=float)
    print(
        f"Średnia po wszystkich dronach -> średnia: {np.nanmean(mean_arr):.4f} m | "
        f"odch. std.: {np.nanstd(mean_arr):.4f} m"
    )


def plot_error_history(error_history, drone_ids, output_path=OUTPUT_ERROR_PLOT_PATH):
    if not error_history["frames"]:
        return

    frames = error_history["frames"]
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)

    colors = {1: "tab:green", 2: "tab:orange"}
    for d_id in drone_ids:
        ax.plot(
            frames,
            error_history["per_drone"][d_id],
            linewidth=1.5,
            color=colors.get(d_id),
            label=f"Błąd - Dron {d_id} [m]",
        )

    ax.plot(
        frames,
        error_history["mean_all_drones"],
        linewidth=1.8,
        linestyle="--",
        color="tab:blue",
        label="Średni błąd (wszystkie drony) [m]",
    )

    ax.set_title("Błąd estymacji pozycji 3D (PSO vs CSV) w kolejnych klatkach")
    ax.set_xlabel("Numer klatki")
    ax.set_ylabel("Błąd euklidesowy [m]")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Zapisano wykres błędów śledzenia do: {output_path}")
    plt.show()
    plt.close(fig)


def main():
    cameras = load_cameras(CAMERA_CSV)
    drones = load_drones(DRONE1_CSV, DRONE2_CSV)
    cam_order = list(cameras.keys())
    drone_ids = [drone.drone_id for drone in drones]

    pso_cfg = PSOConfig(
        num_particles=30,
        num_iterations=25,
        num_drones=len(drones),
        length=drones[0].length if drones else 0.35,
        height=drones[0].height if drones else 0.15,
        seed=42,
    )
    optimizer = PSOOptimizer(
        num_particles=pso_cfg.num_particles,
        num_iterations=pso_cfg.num_iterations,
        num_drones=pso_cfg.num_drones,
        w=pso_cfg.w,
        c1=pso_cfg.c1,
        c2=pso_cfg.c2,
        variance=pso_cfg.variance,
        max_velocity=pso_cfg.max_velocity,
        length=pso_cfg.length,
        height=pso_cfg.height,
        seed=pso_cfg.seed,
    )

    captures = {}
    subtractors = {}
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for cam_id in cam_order:
        video_path = DATA_DIR / f"{cam_id}.avi"
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Nie udalo sie otworzyc pliku wideo: {video_path}")
        captures[cam_id] = cap
        subtractors[cam_id] = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False
        )

    win_name = "Wszystkie kamery - PSO 3D i blad sledzenia"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, TILE_W * 2, TILE_H * 2)

    error_history = {
        "frames": [],
        "per_drone": {d_id: [] for d_id in drone_ids},
        "mean_all_drones": [],
    }

    prev_gbest = None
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

        fg_masks = {}
        resized_frames = {}
        for cam_id, cam in cameras.items():
            resized = cv2.resize(
                frames[cam_id], (cam.width, cam.height), interpolation=cv2.INTER_LINEAR
            )
            resized_frames[cam_id] = resized
            fg_masks[cam_id] = extract_foreground_mask(
                resized, subtractors[cam_id], morph_kernel
            )

        ref_positions = np.array(
            [np.asarray(drone.position, dtype=np.float32) for drone in drones],
            dtype=np.float32,
        )
        init_state = ref_positions if prev_gbest is None else prev_gbest

        gbest, best_fitness = optimizer.optimize(
            init_state=init_state,
            masks_by_camera=fg_masks,
            cameras=cameras,
        )
        prev_gbest = gbest.copy()

        frame_errors = {}
        for idx, drone in enumerate(drones):
            err = float(np.linalg.norm(gbest[idx] - ref_positions[idx]))
            frame_errors[drone.drone_id] = err
            error_history["per_drone"][drone.drone_id].append(err)

        mean_err = float(np.mean(list(frame_errors.values())))
        error_history["frames"].append(frame_idx)
        error_history["mean_all_drones"].append(mean_err)

        print(
            f"Klatka {frame_idx:04d} | fitness={best_fitness:.4f} | "
            + " | ".join(
                f"błąd D{d_id}: {frame_errors[d_id]:.3f} m" for d_id in drone_ids
            )
            + f" | średni błąd: {mean_err:.3f} m"
        )

        grid_frames = {}
        for cam_id, cam in cameras.items():
            vis = overlay_motion_mask(resized_frames[cam_id], fg_masks[cam_id])

            for drone in drones:
                color = (0, 255, 0) if drone.drone_id == 1 else (0, 165, 255)
                coverage = drone.evaluate_motion_coverage(fg_masks[cam_id], cam)
                drone.draw_on_image(vis, cam, color=color, coverage=coverage)

            cv2.putText(
                vis,
                f"{cam_id} | fit: {best_fitness:.3f} | err: {mean_err:.2f}m",
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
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

    print_error_summary(error_history, drone_ids)
    plot_error_history(error_history, drone_ids, OUTPUT_ERROR_PLOT_PATH)


if __name__ == "__main__":
    main()