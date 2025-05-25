from flask import Flask, request, jsonify, render_template, send_from_directory
import os
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from PIL import Image
import method.image_process as image_process
from method.image_process import FaceNetWithClassifier, facenet
from ultralytics import YOLO
import torch
import torch.nn as nn
import pickle
import io
import time

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB 文件大小限制

# 允许的文件扩展名
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# 全局加载模型
yolomodel = None
facemodel = None
idx_to_label = None
device = torch.device("cpu")


def load_models():
    """在应用启动时加载模型"""
    global yolomodel, facemodel, idx_to_label
    try:
        print("正在加载YOLO模型...")
        yolomodel = YOLO('./model/best.pt')

        print("正在加载FaceNet模型...")
        facemodel = torch.load('./model/inceptionresnet_facenet_model.pth', map_location=device)
        facemodel.eval()

        print("正在加载标签映射...")
        with open('./model/idx_to_label.pkl', 'rb') as f:
            idx_to_label = pickle.load(f)

        print("所有模型加载完成!")
    except Exception as e:
        print(f"加载模型失败: {str(e)}")
        raise


# 应用启动时加载模型
load_models()


def allowed_file(filename):
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    # 检查是否有文件被上传
    if 'file' not in request.files:
        # 尝试从内存中读取图像数据
        if request.content_type.startswith('image/'):
            try:
                # 直接从请求数据读取图像
                img_bytes = request.data
                nparr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is None:
                    return jsonify({"error": "无效的图像数据", "code": 400}), 400

                # 生成唯一文件名
                timestamp = int(time.time())
                filename = f"camera_capture_{timestamp}.jpg"
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                cv2.imwrite(file_path, img)

                return process_and_respond(file_path, filename)

            except Exception as e:
                return jsonify({"error": f"处理图像数据失败: {str(e)}", "code": 400}), 400
        else:
            return jsonify({"error": "没有文件部分", "code": 400}), 400

    file = request.files['file']

    # 检查是否选择了文件
    if file.filename == '':
        return jsonify({"error": "没有选择文件", "code": 400}), 400

    # 检查文件类型
    if file.filename != 'blob' and not allowed_file(file.filename):  # 允许blob类型的摄像头捕获
        return jsonify({"error": "不允许的文件类型", "code": 400}), 400

    # 安全保存文件名
    filename = secure_filename(file.filename if file.filename != 'blob' else f"camera_capture_{int(time.time())}.jpg")
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        file.save(file_path)

        # 检查文件大小
        if os.path.getsize(file_path) > app.config['MAX_CONTENT_LENGTH']:
            os.remove(file_path)
            return jsonify({"error": "文件大小超过5MB限制", "code": 400}), 400

        return process_and_respond(file_path, filename)

    except Exception as e:
        # 如果处理过程中发生错误，删除已上传的文件
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)
        app.logger.error(f"处理失败: {str(e)}")
        return jsonify({"error": f"处理失败: {str(e)}", "code": 500}), 500


def process_and_respond(file_path, filename):
    """处理图像并返回响应"""
    try:
        start_time = time.time()
        label, processed_image_path = image_processing(file_path)
        processing_time = round(time.time() - start_time, 2)

        # 生成处理后图片的URL
        processed_image_url = f"/uploads/{os.path.basename(processed_image_path)}"

        return jsonify({
            "message": "处理成功",
            "filename": filename,
            "processed_image_url": processed_image_url,
            "label": label,
            "processing_time": processing_time
        })
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise e


def image_processing(image_path):
    """使用预加载的模型处理图像"""
    try:
        label, processed_image_path = image_process.facenet(
            image_path, yolomodel, facemodel, device, idx_to_label
        )
        return label, processed_image_path
    except Exception as e:
        raise Exception(f"图像处理错误: {str(e)}")


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)