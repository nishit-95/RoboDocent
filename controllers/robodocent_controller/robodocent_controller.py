from controller import Robot
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from ultralytics import YOLO
import pyttsx3
import threading

# It is the start point of the code of the robot controller
robot = Robot()
timestep = int(robot.getBasicTimeStep())

# Get the Motors and set it's initial position.
leftMotor = robot.getDevice('left wheel motor')
rightMotor = robot.getDevice('right wheel motor')
leftMotor.setPosition(float('inf'))
rightMotor.setPosition(float('inf'))
leftMotor.setVelocity(0.0)
rightMotor.setVelocity(0.0)

# For detect the view, we are getting the camera property.
camera = robot.getDevice('camera')
camera.enable(timestep)
cam_width = camera.getWidth()
cam_height = camera.getHeight()

# For the get of all 8 sensors of the robot.
ps = []
for i in range(8):
    sensor = robot.getDevice(f'ps{i}')
    sensor.enable(timestep)
    ps.append(sensor)

# We are checking whether the yolo model is working well.
print("Load 'YOLOv8n' and make it ready for Use")
yolo_model = YOLO("yolov8n.pt")

# Use of classifier and trained to recognize of the objects.
print("Loads MobileNetV2")
checkpoint = torch.load("exhibit_model.pth", map_location="cpu")
class_names = checkpoint["class_names"]

exhibit_model = models.mobilenet_v2(weights=None)
exhibit_model.classifier[1] = nn.Linear(exhibit_model.last_channel, len(class_names))
exhibit_model.load_state_dict(checkpoint["model_state_dict"])
exhibit_model.eval()

# Set the images of the camera.
exhibit_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# This are the constent values.
MAX_SPEED = 6.28               
BASE_SPEED = 4.0               
TURN_GAIN = 2.5                
OBSTACLE_THRESHOLD = 80.0
VISION_INTERVAL = 5            
MIN_VISITOR_AREA = 800         
MAX_VISITOR_AREA = 18000       
YOLO_CONF = 0.20
EXHIBIT_CONF = 0.60
PRESENT_STEPS = 250            
TOTAL_EXHIBITS = 4

# Check whether the robot and visitor close.
EXHIBIT_NEAR_IR = 72.0
NEAR_VISITOR_AREA = 3000

# These are updating at the time of the code execution.
step_count = 0
visitor_found = False
visitor_area = 0.0
visitor_cx = cam_width / 2
visitor_memory = 0
present_timer = 0
visited_exhibits = set()

# check that two speech are not running at same time.
speech_lock = threading.Lock()


def get_camera_frame():
    """Get the image with BGR format."""
    raw = camera.getImage()
    if raw is None:
        return None
    img = np.frombuffer(raw, np.uint8).reshape((cam_height, cam_width, 4))
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

def speak(text):
    """FOr the speech module integration the background"""
    def _run():
        with speech_lock:
            engine = pyttsx3.init()
            engine.setProperty('rate', 165)
            engine.say(text)
            engine.runAndWait()

    threading.Thread(target=_run, daemon=True).start()


def check_visitor(frame):
    """Find the person from frame and return its size and horizontal position."""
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


def recognize_exhibit(frame):
    """check Is ther any exhibit is in view and return the confidence for that guess."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = exhibit_transform(pil_img).unsqueeze(0)

    with torch.no_grad():
        outputs = exhibit_model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

    return class_names[idx.item()], conf.item()


# Dummy and basic indormation about the exhibits.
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

print("Robot was ready! Starting autonomous tour")

# Main while loop.
while robot.step(timestep) != -1:
    step_count += 1

    # this is checking if robot is still presenting.
    if present_timer > 0:
        present_timer -= 1
        leftMotor.setVelocity(0.0)
        rightMotor.setVelocity(0.0)

        if present_timer == 0:
            if len(visited_exhibits) >= TOTAL_EXHIBITS:
                msg = "That includes all of our gallery tour! Thank you for visiting with me today."
                print(f"[Robot] {msg}\n")
                speak(msg)
            else:
                remaining = TOTAL_EXHIBITS - len(visited_exhibits)
                msg = "Whenever you're ready, please go ahead to the next exhibit!"
                print(f"[Robot] {msg} ({remaining} left on our tour)\n")
                speak(msg)
        continue

    # Check Human and Paintngs every few steps.
    if step_count % VISION_INTERVAL == 0:
        frame = get_camera_frame()
        if frame is not None:
            # Get the visitor and keep a track in case they leave the frame.
            visitor_found, visitor_area, visitor_cx = check_visitor(frame)

            if visitor_found:
                visitor_memory = 15
            elif visitor_memory > 0:
                visitor_memory -= 1

            # Only look for an painting when someone is here or was just seen.
            if visitor_found or visitor_memory > 0:
                front_ir = max(ps[0].getValue(), ps[7].getValue())
                robot_near_painting = front_ir >= EXHIBIT_NEAR_IR
                human_near = visitor_area >= NEAR_VISITOR_AREA

                label, conf = recognize_exhibit(frame)
                # print(
                #     f"[Debug] Exhibit={label} ({conf * 100:.0f}%) | "
                #     f"FrontIR={front_ir:.0f} | VisitorArea={visitor_area:.0f}"
                # )

                # Don't repeat the explanation.
                if (
                    label != "background"
                    and conf >= EXHIBIT_CONF
                    and label not in visited_exhibits
                    and robot_near_painting
                    and human_near
                ):
                    speech = EXHIBIT_INFO.get(label, "Here is one of our featured gallery exhibits!")
                    print("\n------------------------------------------")
                    print(f"[Robot] Hello there! Let me tell you about {label.replace('_', ' ').title()}:")
                    print(f"[Robot] \"{speech}\"")
                    speak(speech)

                    visited_exhibits.add(label)
                    present_timer = PRESENT_STEPS
                    leftMotor.setVelocity(0.0)
                    rightMotor.setVelocity(0.0)
                    continue

    # Check for obstacels before walking.
    ps_values = [sensor.getValue() for sensor in ps]
    right_obstacle = (
        ps_values[0] > OBSTACLE_THRESHOLD
        or ps_values[1] > OBSTACLE_THRESHOLD
        or ps_values[2] > OBSTACLE_THRESHOLD
    )
    left_obstacle = (
        ps_values[5] > OBSTACLE_THRESHOLD
        or ps_values[6] > OBSTACLE_THRESHOLD
        or ps_values[7] > OBSTACLE_THRESHOLD
    )

    # Avoid the obstacles with both directions.
    if left_obstacle:
        leftSpeed = BASE_SPEED
        rightSpeed = -BASE_SPEED * 0.6
    elif right_obstacle:
        leftSpeed = -BASE_SPEED * 0.6
        rightSpeed = BASE_SPEED

    # Follow the visitor when visible; otherwise turn in place to look for them.
    elif visitor_found:
        if visitor_area > MAX_VISITOR_AREA:
            # when the robot is near to the human stop there.
            leftSpeed = 0.0
            rightSpeed = 0.0
        else:
            # Use the visitor's position to go towards them.
            error = (visitor_cx - (cam_width / 2.0)) / (cam_width / 2.0)
            turn = error * TURN_GAIN
            leftSpeed = max(-MAX_SPEED, min(MAX_SPEED, BASE_SPEED + turn))
            rightSpeed = max(-MAX_SPEED, min(MAX_SPEED, BASE_SPEED - turn))
    else:
        # If not found anything, rotate on that place.
        leftSpeed = 2.0
        rightSpeed = -2.0

    # Set the speeds of motors.
    leftMotor.setVelocity(leftSpeed)
    rightMotor.setVelocity(rightSpeed)