#!/usr/bin/env python
# coding: utf-8

# In[1]:


import ultralytics
print("Ultralytics is installed")


# In[2]:


from ultralytics import YOLO


# In[3]:


model = YOLO("yolov8n.pt")


# In[4]:


results = model.predict(
    source="Short.mp4",    
    save=True,             
    stream=True,          
    conf=0.10               
)
for r in results:
    pass


# In[5]:


import os
os.listdir("runs/detect/predict4")


# In[6]:


import cv2
import matplotlib.pyplot as plt

cap = cv2.VideoCapture("runs/detect/predict4/Short.avi")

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




