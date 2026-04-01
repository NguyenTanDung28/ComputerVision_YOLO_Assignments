import cv2
from ultralytics import YOLO

model = YOLO("yolov8m.pt")
#video_path = r"videos/plate_test.mp4"

cap = cv2.VideoCapture("mvideo.mp4")
unique_vehicles = set()

while True:
    ret, frame = cap.read()
    if not ret:
      break
    height, width= frame.shape[:2]
    results = model.track(frame, persist=True,tracker="custom_bytetrack.yaml") #verbose=False)
    
    if results[0].boxes is None or results[0].boxes.id is None:
      continue
    boxes = results[0].boxes.xyxy
    ids = results[0].boxes.id
    classes = results[0].boxes.cls
    
    for box, track_id, cls in zip(boxes, ids, classes):
      x1, y1, x2, y2 = map(int, box)
      track_id = int(track_id)
      label = model.names[int(cls)]
      
      if label not in ["car", "motorcycle", "bus", "truck"]:
        continue
      
      cx = (x1 + x2) // 2
      cy = (y1 + y2) // 2

      # if track_id % 2:
      #    color = (255, 0, 0)
      # else:
      #    color = (0, 255, 0)
      
      #cv2.rectangle(frame, (0, 0), (width//2, height), (0, 255, 0), 2)

      # if label == "car":
      #   unique_vehicles.add(track_id)
      #   color = (0,255,0)
      #   cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2) 
      #   cv2.putText(frame, f"{label} ID:{track_id}",(x1, y1-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
      #   cv2.circle(frame, (cx, cy), 4, (255,0,0), -1)

      # if cx > width//2:
      #    unique_vehicles.add(track_id)
      #    color = (0,255,0)
      #    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2) 
      #    cv2.putText(frame, f"{label} ID:{track_id}",(x1, y1-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
      #    cv2.circle(frame, (cx, cy), 4, (255,0,0), -1)
    
      unique_vehicles.add(track_id)
      color = (0,255,0)
      
      #Vẽ bounding box và thông tin
      cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2) 
      cv2.putText(frame, f"{label} ID:{track_id}",(x1, y1-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
      cv2.circle(frame, (cx, cy), 4, (255,0,0), -1)

    #hiển thị count
    cv2.putText(frame, f"Count: {len(unique_vehicles)}",(5, 30),cv2.FONT_HERSHEY_SIMPLEX, 1,(0,0,255),2)

    cv2.imshow("Vehicle Counting", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()
