from ultralytics import YOLO
import cv2
import datetime
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import time
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
import pickle


class FaceNetWithClassifier(nn.Module):
    def __init__(self, num_classes=98):
        super(FaceNetWithClassifier, self).__init__()
        self.facenet = InceptionResnetV1(pretrained='vggface2')
        self.fc = nn.Linear(512, num_classes)  # 添加全连接层

    def forward(self, x):
        x = self.facenet(x)  # 获取 512 维的嵌入向量
        x = self.fc(x)      # 映射到 num_classes 维
        return x
# 读取字典


def facenet(img_path, yolomodel, facemodel, device, idx_to_label):
    # 读取原始图像
    image = cv2.imread(img_path)
    if image is None:
        raise ValueError(f"无法读取图像: {img_path}")

    # 深拷贝一份用于绘制结果
    output_image = image.copy()

    # YOLO检测人脸
    results = yolomodel(image, conf=0.6)
    boxes = results[0].boxes

    if len(boxes) > 0:
        # 获取第一个检测框的坐标
        x1, y1, x2, y2 = map(int, boxes.xyxy[0])

        # 裁剪人脸区域
        cropped_img = image[y1:y2, x1:x2]

        # 保存裁剪的人脸（可选）
        current_time = datetime.datetime.now().strftime("%H%M%S")
        cv2.imwrite(f"../dataset/{current_time}.jpg", cropped_img)
        print(f"保存人脸成功：{current_time}.jpg")

        # 人脸识别（预测标签）
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        img = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
        img = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = facemodel(img)
            pred_class = torch.argmax(F.softmax(outputs, dim=1), dim=-1)
            label = idx_to_label[int(pred_class)]

        # 在原始图像上绘制红框和标签
        color = (0, 0, 255)  # 红色 (BGR格式)
        thickness = 2

        # 绘制矩形框
        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, thickness)

        # 在框上方显示标签
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]

        # 确保文本不超出图像顶部
        text_y = max(y1 - 10, 20)
        cv2.putText(output_image, label, (x1, text_y), font, font_scale, color, thickness)

        # 保存带框的图像
        output_path = f"./uploads/{current_time}daikuang.jpg"
        cv2.imwrite(output_path, output_image)
        print(f"保存带框图像成功：{output_path}")

        return label,output_path

    else:
        print("未检测到目标")
        return None, None
