import xml.etree.ElementTree as ET
from pathlib import Path
import shutil

# ======= CONFIG (sửa theo nhu cầu) =======
ANN_DIR     = Path("/home/tien/chuyendoi_dataset/SeaShips(7000)/Annotations")      # Thư mục .xml (VOC)
IMG_DIR     = Path("/home/tien/chuyendoi_dataset/SeaShips(7000)/JPEGImages")       # Thư mục ảnh gốc
OUT_DIR     = Path("/home/tien/chuyendoi_dataset/SeaShips(7000)/newlabel")         # Thư mục đầu ra
COPY_IMAGES = True                     # Copy ảnh sang out_dir/images
PRESERVE_EMPTY = True                  # Tạo .txt rỗng nếu không có bbox hợp lệ
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]  # Đuôi ảnh có thể gặp
# =========================================

# SeaShips classes (ID cố định 0..5)
SEASHIPS_CLASSES = [
    "ore carrier",           # 0
    "bulk cargo carrier",    # 1
    "container ship",        # 2
    "fishing boat",          # 3
    "general cargo ship",    # 4
    "passenger ship"         # 5
]
CLASS_TO_ID = {c: i for i, c in enumerate(SEASHIPS_CLASSES)}

def ensure_dirs():
    (OUT_DIR / "labels").mkdir(parents=True, exist_ok=True)
    if COPY_IMAGES:
        (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    # write classes.txt (đúng thứ tự)
    (OUT_DIR / "classes.txt").write_text(
        "\n".join(SEASHIPS_CLASSES), encoding="utf-8"
    )

def clip(v, lo, hi):
    return max(lo, min(hi, v))

def voc_to_yolo(xmin, ymin, xmax, ymax, w, h):
    xmin = clip(float(xmin), 0, w - 1)
    xmax = clip(float(xmax), 0, w - 1)
    ymin = clip(float(ymin), 0, h - 1)
    ymax = clip(float(ymax), 0, h - 1)
    bw = xmax - xmin
    bh = ymax - ymin
    if bw <= 0 or bh <= 0:
        return None
    xc = xmin + bw / 2.0
    yc = ymin + bh / 2.0
    return (xc / w, yc / h, bw / w, bh / h)

def find_image(stem: str):
    for ext in IMAGE_EXTS:
        p = IMG_DIR / f"{stem}{ext}"
        if p.is_file():
            return p
    return None

def convert_one(xml_path: Path):
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as e:
        print(f"[WARN] Parse lỗi {xml_path.name}: {e}")
        return 0, False

    size = root.find("size")
    if size is None:
        return 0, False
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    lines = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        if name_node is None or not name_node.text:
            continue
        cls_name = name_node.text.strip()
        if cls_name not in CLASS_TO_ID:
            continue
        cid = CLASS_TO_ID[cls_name]
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = bnd.find("xmin").text
        ymin = bnd.find("ymin").text
        xmax = bnd.find("xmax").text
        ymax = bnd.find("ymax").text
        y = voc_to_yolo(xmin, ymin, xmax, ymax, w, h)
        if y is None:
            continue
        lines.append(f"{cid} {y[0]:.6f} {y[1]:.6f} {y[2]:.6f} {y[3]:.6f}")

    # ghi nhãn
    out_txt = OUT_DIR / "labels" / f"{xml_path.stem}.txt"
    if lines or PRESERVE_EMPTY:
        out_txt.write_text("\n".join(lines), encoding="utf-8")

    # copy ảnh (nếu có)
    copied = False
    if COPY_IMAGES:
        img = find_image(xml_path.stem)
        if img is not None:
            dst = OUT_DIR / "images" / img.name
            if not dst.exists():
                try:
                    shutil.copy2(str(img), str(dst))
                    copied = True
                except Exception as e:
                    print(f"[WARN] Copy ảnh lỗi {img} → {dst}: {e}")
        else:
            print(f"[WARN] Không tìm thấy ảnh cho {xml_path.stem} ({IMAGE_EXTS})")

    return len(lines), copied

def main():
    ensure_dirs()
    xml_files = sorted(ANN_DIR.glob("*.xml"))
    if not xml_files:
        print(f"[ERROR] Không có XML trong: {ANN_DIR.resolve()}")
        return

    total = len(xml_files)
    boxes = 0
    copied = 0
    for x in xml_files:
        b, c = convert_one(x)
        boxes += b
        copied += int(c)
        print(f"✅ {x.name}: {b} boxes{' | +img' if c else ''}")

    print("\n=== SUMMARY ===")
    print(f"XML files     : {total}")
    print(f"Total boxes   : {boxes}")
    print(f"Labels dir    : {(OUT_DIR/'labels').resolve()}")
    print(f"classes.txt   : {(OUT_DIR/'classes.txt').resolve()}")
    if COPY_IMAGES:
        print(f"Images copied : {copied}")
        print(f"Images dir    : {(OUT_DIR/'images').resolve()}")

if __name__ == "__main__":
    main()
