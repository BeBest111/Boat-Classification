import os
from collections import Counter

label_folder = "/home/tien/chuyendoi_dataset/SeaShips(7000)/newlabel/labels"

counter = Counter()

for file_name in os.listdir(label_folder):
    if not file_name.endswith(".txt"):
        continue
    with open(os.path.join(label_folder, file_name), "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            counter[cls] += 1

print("📊 Số lượng nhãn theo từng class:")
for cls_id, count in sorted(counter.items()):
    print(f"Class {cls_id}: {count} bounding boxes")

print("\n✅ Nếu chỉ thấy 5 class (0–4), tức là bạn đã gộp thành công!")
