"""Auto-label saved wrist-camera frames with GroundingDINO+SAM2+hue (perceive.find_cubes) and train a small YOLO-seg
whose classes are the cube colours. Usage: python yolo_train.py [label|train|all]"""
import random, sys, shutil
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "yolo_data"
CLASSES = ["red", "orange", "yellow", "green", "blue", "purple"]


def label():
    import perceive
    imgs = sorted(p for p in (ROOT / "runs").rglob("*") if p.suffix in (".jpg", ".png") and "overview_last" not in p.name)
    random.seed(0); random.shuffle(imgs)
    shutil.rmtree(DATA, ignore_errors=True)
    n = {"train": 0, "val": 0}
    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        if img is None or img.shape[:2] != (720, 1280): continue
        cubes = perceive.find_cubes(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        rows = []
        for col, d in cubes.items():
            cnt = max(cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
            cnt = cv2.approxPolyDP(cnt, 2, True)[:, 0]
            if len(cnt) < 3: continue
            rows.append(f"{CLASSES.index(col)} " + " ".join(f"{x / 1280:.5f} {y / 720:.5f}" for x, y in cnt))
        split = "val" if i % 7 == 0 else "train"
        (DATA / split / "images").mkdir(parents=True, exist_ok=True); (DATA / split / "labels").mkdir(parents=True, exist_ok=True)
        name = f"{i:04d}"
        cv2.imwrite(str(DATA / split / "images" / f"{name}.jpg"), img)
        (DATA / split / "labels" / f"{name}.txt").write_text("\n".join(rows))
        n[split] += 1
    (DATA / "data.yaml").write_text(f"path: {DATA}\ntrain: train/images\nval: val/images\nnames: {CLASSES}\n")
    print("labelled", n)


def train():
    from ultralytics import YOLO
    m = YOLO("yolo11n-seg.pt")
    m.train(data=str(DATA / "data.yaml"), epochs=80, imgsz=640, batch=16, device="mps", project=str(ROOT / "yolo_runs"),
            name="cubes", exist_ok=True, plots=False, fliplr=0.5, degrees=10, hsv_h=0.0)   # hue jitter off: hue IS the class
    print("best:", ROOT / "yolo_runs/cubes/weights/best.pt")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("label", "all"): label()
    if cmd in ("train", "all"): train()
