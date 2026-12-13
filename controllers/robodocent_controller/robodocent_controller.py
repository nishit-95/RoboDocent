from controller import Robot
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from ultralytics import YOLO
import pyttsx3, threading

# Initialize Robot and timestep
robot = Robot()
timestep = int(robot.getBasicTimeStep())

# 1. Initialize Wheel Motors
left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

# 2. Initialize Camera
camera = robot.getDevice('camera')
camera.enable(timestep)
cam_width = camera.getWidth()
cam_height = camera.getHeight()

# 3. Initialize 8 IR Proximity Sensors (ps0 - ps7)
ps = []
for i in range(8):
    sensor = robot.getDevice(f'ps{i}')
    sensor.enable(timestep)
    ps.append(sensor)

# 4. Load YOLOv8n (Module 2: Visitor Tracking)
print("Loading YOLOv8n...")
yolo_model = YOLO("yolov8n.pt")

# 5. Load Fine-Tuned MobileNetV2 (Module 3: Exhibit Recognition)
print("Loading MobileNetV2 exhibit classifier...")
checkpoint = torch.load("exhibit_model.pth", map_location="cpu")
class_names = checkpoint["class_names"]

exhibit_model = models.mobilenet_v2(weights=None)
exhibit_model.classifier[1] = nn.Linear(exhibit_model.last_channel, len(class_names))
exhibit_model.load_state_dict(checkpoint["model_state_dict"])
exhibit_model.eval()

exhibit_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Exhibit Descriptions (customize these to match your 4 gallery artworks)
EXHIBIT_INFO = {
    "exhibit_1": "Exhibit 1: Welcome to the first gallery piece, showcasing classical form and detail.",
    "exhibit_2": "Exhibit 2: Notice the relief carving and texture in this historic panel.",
    "exhibit_3": "Exhibit 3: This piece highlights contrast, lighting, and perspective.",
    "exhibit_4": "Exhibit 4: Our final featured exhibit in the RoboDocent tour.",
}

# Control Parameters
MAX_SPEED = 6.28
BASE_SPEED = 4.0
TURN_GAIN = 2.5               # Jitna zyada, utna fast visitor ki taraf mudega
OBSTACLE_THRESHOLD = 80.0
VISION_INTERVAL = 5           # Fast tracking ke liye 10 se 5 kar diya
MIN_VISITOR_AREA = 800        # Minimum size (isse chhota matlab door hai)
MAX_VISITOR_AREA = 18000      # Maximum size (isse bada matlab bahut paas hai -> stop)
YOLO_CONF = 0.20
EXHIBIT_CONF = 0.60
PRESENT_STEPS = 250          # Pause duration (~3s) when presenting an exhibit
TOTAL_EXHIBITS = 4
visitor_memory = 0
EXHIBIT_NEAR_IR = 72.0        # Front IR value jab robot painting ke paas ho (80 se pehle trigger hoga)
NEAR_VISITOR_AREA = 3000      # Human bhi paas hona chahiye (console dekh kar tune kar sakte ho)


# State Variables
step_count = 0
visitor_found = False
visitor_area = 0.0
visitor_cx = cam_width / 2
present_timer = 0
last_presented_exhibit = None
visited_exhibits = set()

print("RoboDocent ready! Following visitor...")

speech_lock = threading.Lock()

def get_camera_frame():
    """Convert Webots BGRA camera buffer into a 3-channel BGR OpenCV image."""
    raw = camera.getImage()
    if raw is None:
        return None
    img = np.frombuffer(raw, np.uint8).reshape((cam_height, cam_width, 4))
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

def speak(text):
    def _run():
        with speech_lock:
            engine = pyttsx3.init()
            engine.setProperty('rate', 165)
            engine.say(text)
            engine.runAndWait()
    threading.Thread(target=_run, daemon=True).start()
    
def check_visitor(frame):
    """Module 2: Return (found, max_area, center_x) of the closest visitor."""
    results = yolo_model(frame, classes=[0], conf=YOLO_CONF, verbose=False)
    max_area = 0.0
    best_cx = cam_width / 2

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            area = (x2 - x1) * (y2 - y1)
            if area > max_area:
                max_area = area
                best_cx = (x1 + x2) / 2.0

    return (max_area >= MIN_VISITOR_AREA), max_area, best_cx

print("RoboDocent ready! Following visitor...")

def recognize_exhibit(frame):
    """Module 3: Classify camera frame with MobileNetV2 and return (label, confidence)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = exhibit_transform(pil_img).unsqueeze(0)

    with torch.no_grad():
        outputs = exhibit_model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

    return class_names[idx.item()], conf.item()
    
    
EXHIBIT_INFO = {
    "exhibit_1": (
        "Welcome! Right in front of us is 'The Whispering Horizon', painted by Elena Vance in 1894. "
        "Notice how she used soft brushwork and deep twilight colors to pull your eyes toward the skyline. "
        "It's one of the most peaceful pieces in our gallery!"
    ),
    "exhibit_2": (
        "Ah, great stop! This is 'Echoes of Stone' by Marcus Thorne from 1922. "
        "If you look closely at the carved relief, you can see how the lighting creates deep shadows "
        "that make the stonework look almost alive."
    ),
    "exhibit_3": (
        "Here we have something very different—'Geometry in Motion', created by Sora Takahashi in 1968. "
        "Instead of traditional scenery, the artist used sharp perspective lines and bold contrast "
        "to give a flat canvas a real sense of movement."
    ),
    "exhibit_4": (
        "And this is 'Solitude in Blue' by Clara Moretti, painted in 2015. "
        "She layered different shades of a single color to create a calm, reflective mood. "
        "Take a moment to enjoy the glow in the center!"
    ),
}

print("RoboDocent ready! Starting autonomous tour...")

# Main Control Loop
while robot.step(timestep) != -1:
    step_count += 1

    # Exhibit present karte waqt ruk jao
    if present_timer > 0:
        present_timer -= 1
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)
        
        
        if present_timer == 0:
            if len(visited_exhibits) >= TOTAL_EXHIBITS:
                msg = "That wraps up our gallery tour! Thank you for visiting with me today."
                print(f"[RoboDocent] {msg}\n")
                speak(msg)
            else:
                remaining = TOTAL_EXHIBITS - len(visited_exhibits)
                msg = "Whenever you're ready, please go ahead to the next exhibit!"
                print(f"[RoboDocent] {msg} ({remaining} left on our tour)\n")
                speak(msg)
        continue

    # --- VISION PIPELINE (MODULES 2 & 3) ---
    if step_count % VISION_INTERVAL == 0:
        frame = get_camera_frame()
        if frame is not None:
            # Module 2: Visitor Tracking
            visitor_found, visitor_area, visitor_cx = check_visitor(frame)

            if visitor_found:
                visitor_memory = 15   # Reset memory (~15 vision checks)
            elif visitor_memory > 0:
                visitor_memory -= 1

            # Module 3: Exhibit Recognition (only when the robot and visitor are near)
            if visitor_found or visitor_memory > 0:
                front_ir = max(ps[0].getValue(), ps[7].getValue())
                robot_near_painting = front_ir >= EXHIBIT_NEAR_IR
                human_near = visitor_area >= NEAR_VISITOR_AREA

                label, conf = recognize_exhibit(frame)
                print(
                    # f"[Debug] {label} ({conf*100:.0f}%) | "
                    # f"IR0={front_ir_left:.0f} IR7={front_ir_right:.0f} | "
                    # f"VisArea={visitor_area:.0f}"
                )

                if (
                    label != "background"
                    and conf >= EXHIBIT_CONF
                    and label not in visited_exhibits
                    and robot_near_painting
                    and human_near
                ):
                    speech = EXHIBIT_INFO.get(label, "Here is one of our featured gallery exhibits!")
                    print("\n------------------------------------------")
                    print(f"[RoboDocent] Hello there! Let me tell you about {label.replace('_', ' ').title()}:")
                    print(f"[RoboDocent] \"{speech}\"")
                    print("------------------------------------------\n")
                    speak(speech)

                    visited_exhibits.add(label)
                    present_timer = PRESENT_STEPS
                    left_motor.setVelocity(0.0)
                    right_motor.setVelocity(0.0)
                    continue

    # --- MODULE 1: OBSTACLE AVOIDANCE (High Priority) ---
    ps_values = [sensor.getValue() for sensor in ps]
    right_obstacle = ps_values[0] > OBSTACLE_THRESHOLD or ps_values[1] > OBSTACLE_THRESHOLD or ps_values[2] > OBSTACLE_THRESHOLD
    left_obstacle = ps_values[5] > OBSTACLE_THRESHOLD or ps_values[6] > OBSTACLE_THRESHOLD or ps_values[7] > OBSTACLE_THRESHOLD

    if left_obstacle:
        left_speed = BASE_SPEED
        right_speed = -BASE_SPEED * 0.6
    elif right_obstacle:
        left_speed = -BASE_SPEED * 0.6
        right_speed = BASE_SPEED

    # --- VISITOR FOLLOWING LOGIC ---
    elif visitor_found:
        if visitor_area > MAX_VISITOR_AREA:
            # Visitor ke bahut paas aa gaya -> ruk jao
            left_speed = 0.0
            right_speed = 0.0
        else:
            # Error: -1.0 (full left) se +1.0 (full right)
            error = (visitor_cx - (cam_width / 2.0)) / (cam_width / 2.0)
            turn = error * TURN_GAIN
            left_speed = max(-MAX_SPEED, min(MAX_SPEED, BASE_SPEED + turn))
            right_speed = max(-MAX_SPEED, min(MAX_SPEED, BASE_SPEED - turn))
    else:
        # Visitor nahi dikh raha -> dheere ghoom kar search karo
        left_speed = 2.0
        right_speed = -2.0

    left_motor.setVelocity(left_speed)
    right_motor.setVelocity(right_speed)