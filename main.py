from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "S1"

CAM_NAME = "cam_1"
WIN_W = 1920
WIN_H = 1080


def main():
    video_path = DATA_DIR / f"{CAM_NAME}.avi"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nie udalo sie otworzyc pliku wideo: {video_path}")

    win_mask = "Maska MOG2"
    win_vis = "Podswietlenie ruchu"
    cv2.namedWindow(win_mask, cv2.WINDOW_NORMAL)
    cv2.namedWindow(win_vis, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_mask, WIN_W, WIN_H)
    cv2.resizeWindow(win_vis, WIN_W, WIN_H)

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=200, varThreshold=25, detectShadows=True
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_1080 = cv2.resize(frame, (WIN_W, WIN_H), interpolation=cv2.INTER_LINEAR)

        fg_mask = bg_subtractor.apply(frame_1080)
        _, fg_binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_clean = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, kernel, iterations=1)
        fg_clean = cv2.dilate(fg_clean, kernel, iterations=2)

        overlay = frame_1080.copy()
        overlay[fg_clean > 0] = (0, 255, 0)
        vis = cv2.addWeighted(frame_1080, 0.75, overlay, 0.25, 0)

        cv2.imshow(win_mask, fg_clean)
        cv2.imshow(win_vis, vis)

        key = cv2.waitKey(25) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            cv2.waitKey(0)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()