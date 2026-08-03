"""
Script لتقسيم الـ dataset إلى train/val
وترتيبهم في الشكل اللي YOLOv8 محتاجه
"""

import os
import random
import shutil

# المسارات الحالية (عدّلهم لو مختلفين عندك)
SOURCE_IMAGES = "JPEGImages"
SOURCE_LABELS = "object detection/labels"

# المسار الجديد اللي هيتبني فيه الـ dataset المنظم
OUTPUT_DIR = "dataset"

TRAIN_RATIO = 0.8   # 80% train / 20% val
SEED = 42            # عشان النتيجة تبقى ثابتة كل مرة تشغل السكريبت


def find_label_file(label_root, base_name):
    """يدور على ملف الـ label جوه أي subfolder"""
    for root, dirs, files in os.walk(label_root):
        for f in files:
            if os.path.splitext(f)[0] == base_name and f.lower().endswith(".txt"):
                return os.path.join(root, f)
    return None


def main():
    random.seed(SEED)

    image_files = [f for f in os.listdir(SOURCE_IMAGES)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    print(f"📷 لقيت {len(image_files)} صورة")

    random.shuffle(image_files)
    split_idx = int(len(image_files) * TRAIN_RATIO)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    print(f"🚂 Train: {len(train_files)} صورة")
    print(f"🧪 Val:   {len(val_files)} صورة")

    # بناء الفولدرات
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

    def copy_split(files, split_name):
        missing = 0
        for img_file in files:
            base_name = os.path.splitext(img_file)[0]

            # نسخ الصورة
            src_img = os.path.join(SOURCE_IMAGES, img_file)
            dst_img = os.path.join(OUTPUT_DIR, "images", split_name, img_file)
            shutil.copy2(src_img, dst_img)

            # نسخ الـ label المطابق
            label_path = find_label_file(SOURCE_LABELS, base_name)
            if label_path:
                dst_label = os.path.join(OUTPUT_DIR, "labels", split_name, base_name + ".txt")
                shutil.copy2(label_path, dst_label)
            else:
                missing += 1
                print(f"   ⚠️ label مفقود لـ: {img_file}")

        if missing == 0:
            print(f"   ✅ {split_name}: كل الـ labels اتنسخت بنجاح")

    print("\nبينسخ الـ train...")
    copy_split(train_files, "train")

    print("\nبينسخ الـ val...")
    copy_split(val_files, "val")

    print(f"\n🎉 خلصنا! الـ dataset المنظم موجود في: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()