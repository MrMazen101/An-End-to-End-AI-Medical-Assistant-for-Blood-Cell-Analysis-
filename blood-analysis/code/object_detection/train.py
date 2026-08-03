from ultralytics import YOLO

def main():
    # yolov8s بدل yolov8n - سعة أعلى شوية بدون خسارة كبيرة في السرعة
    model = YOLO('yolov8s.pt')

    results = model.train(
        data='data.yaml',
        epochs=150,
        imgsz=640,
        batch=16,
        device=0,
        patience=40,        # صبر أكتر قبل ما يوقف - كان بيوقف بدري عند 18
        project='runs',
        name='wbc_detect_v2',
        workers=2,

        # --- Data Augmentation أقوى (يعمل تنويع افتراضي على نفس الـ 292 صورة) ---
        hsv_h=0.015,
        hsv_s=0.8,          # تنويع أقوى في التشبع اللوني
        hsv_v=0.5,          # تنويع أقوى في الإضاءة
        degrees=15,          # دوران عشوائي حتى 15 درجة
        translate=0.15,
        scale=0.6,           # تكبير/تصغير عشوائي
        shear=5.0,
        fliplr=0.5,
        flipud=0.3,          # صور microscopy مفيش فرق فوق/تحت، فمفيد نفعّلها
        mosaic=1.0,
        mixup=0.15,          # يخلط صورتين مع بعض - بيحسن الـ generalization
        copy_paste=0.1,      # ينسخ الخلايا بين الصور - مفيد جداً مع dataset صغير
    )

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()