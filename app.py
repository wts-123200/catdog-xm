import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np

# 1. 页面基本设置
st.set_page_config(page_title="猫狗智能检测", layout="centered")
st.title("🐱 智能猫狗目标检测系统 🐶")
st.write("上传图片，即可实时看到 YOLOv8 AI 的精准框选结果！")

# 2. 侧边栏：用来放控制滑块
with st.sidebar:
    st.header("控制面板")
    # 创建一个置信度滑块，默认值 0.25
    conf_threshold = st.slider("置信度阈值 (Confidence)", min_value=0.1, max_value=1.0, value=0.25)


# 3. 加载你的最强模型 (使用缓存机制，防止每次上传图片都重新加载模型)
@st.cache_resource
def load_model():
    # 注意：这里的路径必须是你训好的那个最好模型的绝对路径！
    # 示例："E:/xiangmu/shuijiaoxiangmu/runs/detect/train3/weights/best.pt"
    return YOLO("best.pt")


model = load_model()

# 4. 主界面：图片上传组件
uploaded_file = st.file_uploader("请在这里上传图片...", type=["jpg", "jpeg", "png"])

# 5. 如果用户上传了图片，就开始处理
if uploaded_file is not None:
    # 将上传的文件转换成 OpenCV 能读取的格式
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    # 显示一个加载动画
    with st.spinner('AI 正在火眼金睛检测中...'):
        # 进行预测
        results = model(img, conf=conf_threshold)

        # 获取画好框的图片数组
        annotated_frame = results[0].plot()

        # 将颜色通道从 BGR (OpenCV格式) 转为 RGB (网页显示格式)
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

    # 在网页上展示原图和结果图进行对比
    st.image(annotated_frame, caption='AI 检测结果', use_container_width=True)
    st.success("检测完成！🎉")