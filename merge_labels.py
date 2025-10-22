import os

# 🧭 Đường dẫn thư mục chứa nhãn YOLO
label_folder = "/home/tien/chuyendoi_dataset/SeaShips(7000)/newlabel/labels"

# ⚙️ Bản đồ gộp class
# 0: ore carrier
# 1: bulk cargo carrier -> cargo carrier
# 2: container ship
# 3: fishing boat
# 4: general cargo ship -> cargo carrier
# 5: passenger ship
merge_map = {
    0: 0,  # ore carrier
    1: 1,  # bulk cargo carrier → cargo carrier
    2: 2,  # container ship
    3: 3,  # fishing boat
    4: 1,  # general cargo ship → cargo carrier
    5: 4   # passenger ship
}

# Duyệt qua tất cả file .txt
for file_name in os.listdir(label_folder):
    if not file_name.endswith(".txt"):
        continue

    path = os.path.join(label_folder, file_name)
    with open(path, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        if cls in merge_map:
            parts[0] = str(merge_map[cls])
        new_lines.append(" ".join(parts))

    with open(path, "w") as f:
        f.write("\n".join(new_lines))

print("✅ Đã gộp class 'bulk cargo carrier' và 'general cargo ship' thành 'cargo carrier'!")
