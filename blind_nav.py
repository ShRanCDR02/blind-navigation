import time
import cv2
from ultralytics import YOLO

# ========== 语音合成模块初始化 ==========
try:
    from pinpong.libs.dfrobot_speech_synthesis import DFRobot_SpeechSynthesis_I2C
    tts = DFRobot_SpeechSynthesis_I2C()  # I2C 地址默认 0x40
    tts.begin()
    tts.setSoundType(tts.FEMALE1)  # 女声，可换 tts.MALE1 等
    TTS_OK = True
except Exception as e:
    print(f"[TTS] 初始化失败，将只打印不播报: {e}")
    TTS_OK = False

# ========== 模型加载 ==========
# 把你的自训模型路径写在这里（.pt 文件）
MODEL_PATH = "best.pt"

model = YOLO(MODEL_PATH)

# ========== 类别映射 ==========
# 必须和训练时 data.yaml 里的顺序完全一致！
# 如果你用的是 YOLOv8/v11 且类别不同，按实际修改
CLASS_NAMES = {
    0: "red_light",
    1: "green_light",
    2: "crosswalk",
    3: "person",
    4: "vehicle",
    5: "obstacle",
}

# ========== 决策与播报参数 ==========
SPEAK_INTERVAL = 10.0       # 同一句话至少间隔 3 秒，避免疯狂重复
last_speak_time = 0.0
last_message = ""

# 推理尺寸：行空板 CPU 算力有限，320 比较稳[reference:2]
IMG_SIZE = 320
CONF_THRES = 0.35          # 置信度阈值，太低会误报，太高会漏报

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("摄像头打不开，检查 USB 摄像头连接")

print("开始运行，按 Ctrl+C 退出")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("读帧失败，跳过")
            time.sleep(0.1)
            continue

        # 行空板算力有限，缩小后再推理
        h, w = frame.shape[:2]
        if w > IMG_SIZE:
            scale = IMG_SIZE / w
            frame_small = cv2.resize(frame, (IMG_SIZE, int(h * scale)))
        else:
            frame_small = frame

        results = model(frame_small, imgsz=IMG_SIZE, device="cpu", verbose=False)

        detected = set()
        for r in results:
            if r.boxes is None:
                continue
            for cls_id in r.boxes.cls.tolist():
                cid = int(cls_id)
                if cid in CLASS_NAMES and float(r.boxes.conf[0]) >= CONF_THRES:
                    detected.add(CLASS_NAMES[cid])

        # ========== 核心决策逻辑 ==========
        message = None

        # 红绿灯必须同时有斑马线才播报（你之前定的规则）
        if "crosswalk" in detected and "green_light" in detected:
            message = "绿灯，斑马线，可以通行"
        elif "crosswalk" in detected and "red_light" in detected:
            message = "红灯，请等待"
        elif "vehicle" in detected:
            message = "前方有车辆，请注意"
        elif "person" in detected:
            message = "前方有行人"
        elif "obstacle" in detected:
            message = "前方有障碍物"

        # ========== 播报（带冷却） ==========
        now = time.time()
        if message and (message != last_message or now - last_speak_time > SPEAK_INTERVAL):
            print(f"[播报] {message}")
            if TTS_OK:
                try:
                    tts.speak(message)
                except Exception as e:
                    print(f"[TTS] 播报失败: {e}")
            last_speak_time = now
            last_message = message

        # 给 CPU 一点喘息，避免 100% 占满
        time.sleep(0.05)

except KeyboardInterrupt:
    print("手动退出")
finally:
    cap.release()
    cv2.destroyAllWindows()