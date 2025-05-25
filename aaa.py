import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

print("PyTorch 版本:", torch.__version__)  # 应输出 2.2.2
mtcnn = MTCNN()
resnet = InceptionResnetV1(pretrained='vggface2').eval()
print("模型加载成功！")