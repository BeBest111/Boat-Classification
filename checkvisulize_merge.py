import os
import cv2

# 🧭 Đường dẫn ảnh và nhãn
img_folder = "/home/tien/chuyendoi_dataset/SeaShips(7000)/newlabel/images"
label_folder = "/home/tien/chuyendoi_dataset/SeaShips(7000)/newlabel/labels"

# 📋 Danh sách class sau khi merge
classes = [
    "ore carrier",
    "cargo carrier",
    "container ship",
    "fishing boat",
    "passenger ship"
]

# 🎨 Hàm hiển thị nhãn lên ảnh
def visualize_label(img_path, label_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ Không thể đọc ảnh: {img_path}")
        return

    h, w, _ = img.shape
    if not os.path.exists(label_path):
        print(f"⚠️ Không có nhãn cho ảnh: {img_path}")
        return

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            cls_id = int(parts[0])
            x, y, bw, bh = map(float, parts[1:5])

            # Chuyển từ tọa độ YOLO (tương đối) sang pixel
            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)

            # Vẽ bounding box và tên class
            color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = classes[cls_id] if cls_id < len(classes) else f"id:{cls_id}"
            cv2.putText(img, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    cv2.imshow("Check merged labels", img)
    cv2.waitKey(0)

# 🖼️ Hiển thị 10 ảnh đầu tiên để kiểm tra
img_files = [f for f in os.listdir(img_folder) if f.endswith((".jpg", ".png"))]

for img_file in img_files[:10]:
    img_path = os.path.join(img_folder, img_file)
    label_path = os.path.join(label_folder, img_file.rsplit(".", 1)[0] + ".txt")
    print(f"🔍 Đang xem ảnh: {img_file}")
    visualize_label(img_path, label_path)

cv2.destroyAllWindows()
