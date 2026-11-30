"""这是推理文件
    输出格式为List

    调用方式如下：

    # 1. 导入你的类
    from inference import VisionDetector

    # 2. 实例化并调用
    detector = VisionDetector()
    results = detector.detect("图片路径.jpg") 
    # 拿到结果： [{"class": "green_light"}, {"class": "crosswalk"}]
"""




import os
import cv2
import torch
import numpy as np
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox

# ================= 配置区 =================
# 使用相对路径（基于当前文件所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, 'weights', 'best.pt') # 假设模型放在同级的 weights 文件夹下

# 你模型里类别的顺序（必须和你的 data.yaml 一模一样！）
CLASS_NAMES = {
    0: 'red_light',
    1: 'green_light',
    2: 'crosswalk',
    3: 'person',
    4: 'vehicle',
    5: 'obstacle'
}
# ==========================================

class VisionDetector:
    def __init__(self, weights_path=WEIGHTS_PATH):
        """初始化模型（只加载一次）"""
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # 检查文件是否存在，防止路径写错报错难懂
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"找不到模型文件: {weights_path}")
            
        self.model = DetectMultiBackend(weights_path, device=self.device, dnn=False, data=None, fp16=False)
        self.stride, self.names, self.pt = self.model.stride, self.model.names, self.model.pt
        self.imgsz = (640, 640) # 如果训练用的是320，这里改成(320, 320)

    def detect(self, image_path):
        """
        接收图片路径，返回纯列表格式: [{"class": "red_light"}, {"class": "crosswalk"}]
        """
        img0 = cv2.imread(image_path)
        if img0 is None:
            print(f"无法读取图片: {image_path}")
            return []

        # 预处理
        img = letterbox(img0, self.imgsz, stride=self.stride, auto=self.pt)[0]
        img = img.transpose((2, 0, 1))[::-1] 
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device)
        img = img.float() / 255.0
        if len(img.shape) == 3:
            img = img[None] 

        # 推理 + NMS
        pred = self.model(img, augment=False, visualize=False)
        pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, classes=None, max_det=1000)

        results = []
        for det in pred:
            if len(det):
                for *xyxy, conf, cls in reversed(det):
                    class_id = int(cls.item())
                    class_name = CLASS_NAMES.get(class_id, "unknown")
                    
                    # 只保留 class 项
                    result_dict = {"class": class_name}
                    results.append(result_dict)

        return results

# ================= 测试代码 =================
if __name__ == '__main__':
    # 实例化检测器
    detector = VisionDetector()
    
    # 用一张测试图跑跑看（这里也要用相对路径或绝对路径）
    test_img = os.path.join(BASE_DIR, 'test_images', 'test1.jpg') 
    
    if os.path.exists(test_img):
        res = detector.detect(test_img)
        print(f"检测成功，返回结果类型: {type(res)}")
        print(f"内容: {res}")
    else:
        print(f"测试图片不存在，请放一张图到 {test_img}")