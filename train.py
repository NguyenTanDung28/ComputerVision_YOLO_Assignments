# import torch
# from ultralytics import YOLO
# import math

# def main():
#     # =========================
#     # 1. KIỂM TRA DEVICE
#     # =========================
#     device = 0 if torch.cuda.is_available() else "cpu"
#     print("Device:", "GPU" if device == 0 else "CPU")

#     if device == 0:
#         print("GPU name:", torch.cuda.get_device_name(0))
#         model = YOLO("yolov8n.pt")
#         results = model.train(
#         data=r"D:\ThiGiacMayTinh\Yolo\dataset\data.yaml",
#         epochs=100,
#         imgsz=640,
#         batch=16,
#         device=device,
#         workers=0,      
#         cache=False, 

#         # ===== optimizer =====
#         optimizer="AdamW",
#         lr0=0.001,
#         lrf=0.01,
#         momentum=0.937,
#         weight_decay=0.0005,

#         # ===== augmentation =====
#         hsv_h=0.015,
#         hsv_s=0.7,
#         hsv_v=0.4,
#         degrees=10,
#         translate=0.1,
#         scale=0.5,
#         fliplr=0.5,

#         # ===== chống overfit =====
#         patience=15,
#         dropout=0.1,

#         # ===== tối ưu =====
#         amp=True,
#         cos_lr=True,

#         exist_ok=True,
#         verbose=True
#     )

# # 🔥 QUAN TRỌNG NHẤT
# if __name__ == "__main__":
#     main()
from ultralytics import YOLO

if __name__ == '__main__':
    model_path = r"D:\ThiGiacMayTinh\Yolo\runs\detect\train\weights\best.pt" 
    model = YOLO(model_path)
    video_path = r"D:\ThiGiacMayTinh\Yolo\dog.mp4"
    print("Bắt đầu nhận diện trên video...")
    results = model.predict(
        source=video_path,
        show=True,     
        save=True,      
        conf=0.5,       
        device=0        
    )
    
    print("Đã test xong! Video kết quả được lưu trong thư mục: runs/detect/predict")