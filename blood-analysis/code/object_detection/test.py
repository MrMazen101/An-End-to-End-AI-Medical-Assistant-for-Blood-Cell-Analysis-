from ultralytics import YOLO

# مسار أفضل موديل اتدرب (النسخة المحسّنة v2)
MODEL_PATH = "runs/detect/runs/wbc_detect_v2/weights/best.pt"

# مصدر الصور اللي عايز تجرب عليها الموديل
SOURCE = "../dataset/images/val"   # ممكن تحطها صورة واحدة أو فولدر أو حتى 0 للـ webcam

def main():
    model = YOLO(MODEL_PATH)

    results = model.predict(
        source=SOURCE,
        conf=0.5,          # threshold الثقة (قللها لو مش بيلاقي حاجات كفاية)
        save=True,          # يحفظ الصور بالـ bounding boxes مرسومة
        show_labels=True,
        show_conf=True,
        project='predictions',
        name='wbc_test_v2'
    )

    print(f"\n✅ النتايج اتحفظت في: predictions/wbc_test_v2/")
    print(f"عدد الصور اللي اتعملها detect: {len(results)}")

if __name__ == "__main__":
    main()