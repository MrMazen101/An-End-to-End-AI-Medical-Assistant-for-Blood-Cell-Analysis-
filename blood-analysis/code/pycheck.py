"""
Script للتأكد من تطابق أسماء الصور مع ملفات الـ labels
قبل ما تعمل train/val split
"""

import os

# غيّر المسارات دي حسب مكان الفولدرات عندك
IMAGES_DIR = "JPEGImages"                   # فولدر الصور الأصلية (360 صورة)
LABELS_DIR = "object detection/labels"      # فولدر الـ labels اللي نزل من CVAT

def get_base_names(folder, extensions):
    """يرجع اسم كل ملف من غير الامتداد (بيدور جوه كل الفولدرات الفرعية كمان)"""
    names = set()
    for root, dirs, files in os.walk(folder):
        for f in files:
            if any(f.lower().endswith(ext) for ext in extensions):
                base = os.path.splitext(f)[0]
                names.add(base)
    return names

def main():
    if not os.path.isdir(IMAGES_DIR):
        print(f"❌ مش لاقي الفولدر: {IMAGES_DIR}")
        return
    if not os.path.isdir(LABELS_DIR):
        print(f"❌ مش لاقي الفولدر: {LABELS_DIR}")
        return

    image_names = get_base_names(IMAGES_DIR, [".jpg", ".jpeg", ".png"])
    label_names = get_base_names(LABELS_DIR, [".txt"])

    print(f"📷 عدد الصور: {len(image_names)}")
    print(f"🏷️  عدد الـ labels: {len(label_names)}")
    print()

    # صور من غير label
    images_without_labels = image_names - label_names
    # labels من غير صورة
    labels_without_images = label_names - image_names

    if not images_without_labels and not labels_without_images:
        print("✅ تمام! كل الصور ليها label مطابق بالظبط، ومفيش labels زيادة.")
    else:
        if images_without_labels:
            print(f"⚠️  {len(images_without_labels)} صورة من غير label:")
            for name in sorted(images_without_labels)[:20]:
                print(f"   - {name}")
            if len(images_without_labels) > 20:
                print(f"   ... و {len(images_without_labels) - 20} كمان")
            print()

        if labels_without_images:
            print(f"⚠️  {len(labels_without_images)} label من غير صورة مطابقة:")
            for name in sorted(labels_without_images)[:20]:
                print(f"   - {name}")
            if len(labels_without_images) > 20:
                print(f"   ... و {len(labels_without_images) - 20} كمان")

if __name__ == "__main__":
    main()