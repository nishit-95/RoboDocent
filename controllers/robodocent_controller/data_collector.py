"""data_collector controller."""

# You may need to import some classes of the controller module. Ex:
#  from controller import Robot, Motor, DistanceSensor
from controller import Robot, Keyboard
import numpy as np
import cv2
import os, time

# create the Robot instance.
robot = Robot()

# get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

# You should insert a getDevice-like function in order to get the
# instance of a device of the robot. Something like:
#  motor = robot.getDevice('motorname')
#  ds = robot.getDevice('dsname')
#  ds.enable(timestep)

camera = robot.getDevice('camera')
camera.enable(timestep)
w, h = camera.getWidth(), camera.getHeight()

kb = Keyboard()
kb.enable(timestep)

KEY_MAP = {
    ord('1'): 'dataset/exhibit_1',
    ord('2'): 'dataset/exhibit_2',
    ord('3'): 'dataset/exhibit_3',
    ord('4'): 'dataset/exhibit_4',
    ord('0'): 'dataset/background',
}

for folder in KEY_MAP.values():
    os.makedirs(folder, exist_ok=True)
    
print("Click the 3D view and press 1-4 (exhibits) or 0 (background) to save a frame.")

# Main loop:
# - perform simulation steps until Webots is stopping the controller
while robot.step(timestep) != -1:
    key = kb.getKey()
    if key in KEY_MAP:
        raw = camera.getImage()
        if raw is not None:
            img = np.frombuffer(raw, np.uint8).reshape((h, w, 4))
            bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            filename = f"{KEY_MAP[key]}/{int(time.time() * 1000)}.jpg"
            cv2.imwrite(filename, bgr)
            print(f"Saved {filename}")

# Enter here exit cleanup code.
