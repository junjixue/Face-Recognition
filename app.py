from flask import Flask, request, jsonify, render_template, send_from_directory
import os
from PIL import Image
import io

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "没有文件部分"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "没有选择文件"}), 400

    # 保存原始图片
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # 图像处理函数（示例：将图片转换为灰度图）
    processed_image = image_processing(file_path)

    # 保存处理后的图片
    processed_image_path = os.path.join(UPLOAD_FOLDER, "processed_" + file.filename)
    processed_image.save(processed_image_path)

    # 返回处理后的图片URL
    processed_image_url = f"/uploads/processed_{file.filename}"
    return jsonify({
        "message": "上传成功",
        "filename": file.filename,
        "processed_image_url": processed_image_url
    })

def image_processing(image_path):
    # 打开图片
    image = Image.open(image_path)
    # 示例处理：转换为灰度图
    processed_image = image.convert("L")
    return processed_image

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)