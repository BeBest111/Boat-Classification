import cv2
from pathlib import Path

# ====== CẤU HÌNH ======
IMG_PATH = "/home/tien/chuyendoi_dataset/SeaShips(7000)/JPEGImages/000001.jpg"  # đổi tên ảnh
LABEL_PATH = "/home/tien/chuyendoi_dataset/SeaShips(7000)/newlabel/labels/000001.txt"  # file YOLO
CLASS_NAMES = [
    "ore carrier",
    "bulk cargo carrier",
    "container ship",
    "fishing boat",
    "general cargo ship",
    "passenger ship"
]
# =====================

# đọc ảnh
img = cv2.imread(IMG_PATH)
h, w = img.shape[:2]

# đọc file YOLO
with open(LABEL_PATH, "r") as f:
    lines = f.readlines()

for line in lines:
    if line.strip() == "":
        continue
    parts = line.strip().split()
    class_id = int(parts[0])
    xc, yc, bw, bh = map(float, parts[1:])

    # convert YOLO (0-1) -> pixel coordinates
    x1 = int((xc - bw / 2) * w)
    y1 = int((yc - bh / 2) * h)
    x2 = int((xc + bw / 2) * w)
    y2 = int((yc + bh / 2) * h)

    # vẽ rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, CLASS_NAMES[class_id], (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

# hiển thị ảnh
cv2.imshow("YOLO Visualization", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
