from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")

    model.train(
        data="Assistive-Hazard-Detection-2-1/data.yaml",  # ✅ use local dataset
        epochs=50,
        imgsz=640,
        batch=4,              # ✅ reduced for your GPU
        device=0,             # GPU
        patience=15,
        cos_lr=True,
        mosaic=1.0,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        workers=0,            # 🔥 fixes Windows multiprocessing error
        verbose=True
    )

    print("Training done!")
    print("Model saved at: runs/detect/train/weights/best.pt")

if __name__ == "__main__":
    main()