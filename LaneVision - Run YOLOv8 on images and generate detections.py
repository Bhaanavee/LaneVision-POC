#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
from ultralytics import YOLO

print("Ultralytics is installed")


# In[3]:


model = YOLO("yolov8n.pt")


# In[4]:


input_video = Path("data/Short.mp4")

results = model.predict(
    source=str(input_video),
    save=True,             
    stream=True,          
    conf=0.10               
)
for r in results:
    pass


# In[5]:


import os

detect_dir = Path("runs/detect")
predict_dirs = [path for path in detect_dir.glob("predict*") if path.is_dir()]
if not predict_dirs:
    raise FileNotFoundError("No YOLO output directory was created in runs/detect")

latest_predict_dir = max(predict_dirs, key=lambda path: path.stat().st_mtime)
print(os.listdir(latest_predict_dir))


# In[6]:


import cv2
import matplotlib.pyplot as plt

video_extensions = {".avi", ".mp4", ".mov", ".mkv"}
output_videos = sorted(
    [
        path
        for path in latest_predict_dir.iterdir()
        if path.is_file() and path.suffix.lower() in video_extensions
    ],
    key=lambda path: path.stat().st_mtime,
    reverse=True
)
if not output_videos:
    raise FileNotFoundError(f"No output video found in {latest_predict_dir}")

output_video = output_videos[0]
print(f"Opening output video: {output_video}")

cap = cv2.VideoCapture(str(output_video))

ret, frame = cap.read()

if ret:
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(8,5))
    plt.imshow(frame_rgb)
    plt.title("YOLO Detection Output Frame")
    plt.axis('off')
    plt.show()
else:
    print("Could not read frame")

cap.release()


# In[ ]:


