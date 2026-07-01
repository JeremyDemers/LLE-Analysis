#!/usr/bin/env python3
# Author Jeremy Demers


import cv2
import time
from datetime import datetime

seconds = time.time()
cap = cv2.VideoCapture(0)

# Get today's date
today: datetime = datetime.now()
formatted_date = today.strftime("%Y%m%d")


def make_4k():
    cap.set(3, 3840)
    cap.set(4, 2160)
    width, height = 3840, 2160
    fps = 30
    return width, height, fps


def make_1080p():
    cap.set(3, 1920)
    cap.set(4, 1080)
    width, height = 1920, 1080
    fps = 60
    return width, height, fps


def make_720p():
    cap.set(3, 1280)
    cap.set(4, 720)
    width, height = 1280, 720
    fps = 60
    return width, height, fps


def make_480p():
    cap.set(3, 640)
    cap.set(4, 480)
    width, height = 640, 480
    fps = 60
    return width, height, fps


# Automatically grab width and height from video feed
# (returns float which we need to convert to integer for later on!)
fr_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # 640
# height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 480
width, height, fps = make_1080p()
# width, height, fps = make_4k()

fourcc = cv2.VideoWriter_fourcc(*'XVID')

# macOS AND LINUX: *'XVID' (macOS users may want to try VIDX as well just in case) WINDOWS *'VIDX'
writer = cv2.VideoWriter(f'./vial_capture_{formatted_date}{seconds}.avi', fourcc, fps, (width, height))
# writer = cv2.VideoWriter(f'./vial_capture_{formatted_date}{seconds}.mp4', fourcc, fps, (width, height))

#  This loop keeps recording until you hit Q or escape the window
#  You may want to instead use some sort of timer, like from time import sleep and then just record for 5 seconds.

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # Write the video
    writer.write(frame)

    # Display the resulting frame
    cv2.imshow('frame', frame)

    # This command quits using the "q" button.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()
