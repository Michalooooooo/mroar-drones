import numpy as np

from src.drone import DRONE_HEIGHT_M, DRONE_LENGTH_M


def normalize_positions(positions):

    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != 3:
            raise ValueError(f"Oczekiwano wektora o dlugosci 3, otrzymano {arr.shape}")
        return arr.reshape(1, 3)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr
    raise ValueError(f"Nieprawidlowy ksztalt wektora pozycji: {arr.shape}")


def compute_projected_bbox(
    position,
    camera,
    image_shape,
    length=DRONE_LENGTH_M,
    height=DRONE_HEIGHT_M,
):

    x, y, z = np.asarray(position, dtype=np.float64)
    half_l = float(length) / 2.0
    half_h = float(height) / 2.0

    corners_3d = np.array(
        [
            [x - half_l, y, z - half_h],
            [x + half_l, y, z - half_h],
            [x + half_l, y, z + half_h],
            [x - half_l, y, z + half_h],
        ],
        dtype=np.float32,
    )

    proj = camera.project_points(corners_3d).reshape(-1, 2)
    xs = np.round(proj[:, 0]).astype(int)
    ys = np.round(proj[:, 1]).astype(int)

    h, w = image_shape[:2]
    x_min = max(0, min(w - 1, int(xs.min())))
    y_min = max(0, min(h - 1, int(ys.min())))
    x_max = max(0, min(w - 1, int(xs.max())))
    y_max = max(0, min(h - 1, int(ys.max())))

    return x_min, y_min, x_max, y_max


def compute_fitness_single_camera(
    positions,
    mask,
    camera,
    length=DRONE_LENGTH_M,
    height=DRONE_HEIGHT_M,
):

    pos_list = normalize_positions(positions)
    scores = []

    for pos in pos_list:
        x_min, y_min, x_max, y_max = compute_projected_bbox(
            pos, camera, mask.shape, length=length, height=height
        )
        if x_max <= x_min or y_max <= y_min:
            scores.append(0.0)
            continue

        roi = mask[y_min:y_max, x_min:x_max]
        white_pixels = float(np.count_nonzero(roi > 0))
        total_pixels = float(roi.size)
        scores.append((white_pixels / total_pixels) if total_pixels > 0 else 0.0)

    return float(np.mean(scores)) if scores else 0.0


def compute_fitness(
    positions,
    masks_by_camera,
    cameras,
    length=DRONE_LENGTH_M,
    height=DRONE_HEIGHT_M,
):

    camera_scores = []
    for cam_id, camera in cameras.items():
        if cam_id not in masks_by_camera:
            continue
        score = compute_fitness_single_camera(
            positions=positions,
            mask=masks_by_camera[cam_id],
            camera=camera,
            length=length,
            height=height,
        )
        camera_scores.append(score)

    return float(np.mean(camera_scores)) if camera_scores else 0.0
