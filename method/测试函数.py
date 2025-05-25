import image_process
from image_process import FaceNetWithClassifier,facenet
from ultralytics import YOLO
import torch
import torch.nn as nn
import pickle

##下面的代码原封不动照抄，可能要改一下相对路径

yolomodel = YOLO('../model/best.pt')
facemodel = torch.load('../model/inceptionresnet_facenet_model.pth', map_location='cpu')
with open('../model/idx_to_label.pkl', 'rb') as f:
    idx_to_label = pickle.load(f)
device = torch.device("cpu")
facemodel.eval()  # 将模型设置为评估模式

img_path = '../dataset/下载.jpeg'
result = image_process.facenet(img_path,yolomodel,facemodel,device,idx_to_label) #返回两个参数 label名称，带框图片地址
print(f"result的第二个元素是：{result[1]}")
print(result)
