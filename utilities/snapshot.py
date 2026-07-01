#!/usr/bin/env python3
# Author Jeremy Demers

import cv2
import time

"""
 When this is run, the video stream from the attached webcam is
 displayed on the screen. when the user presses the spacebar, an
 image is saved to the defined folder path. Change it to whatever
 you would like it to be.

 To end the program press the escape key.
"""

image_count = 1
cap = cv2.VideoCapture(0)  # Generate camera object
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
# cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # turn the autofocus off

cv2.namedWindow("Capture")
while True:
    ret, frame = cap.read()
    cv2.imshow("Capture", frame)
    if not ret:
        break
    k = cv2.waitKey(1)

    if k % 256 == 27:
        # ESC pressed
        print("Escape hit, closing...")
        break
    elif k % 256 == 32:
        img_name = f'{image_count:06d}_{time.time()}.jpg'
        cv2.imwrite(f'./images/{img_name}', frame)  # folder you want to save the images
        print(f'{img_name} written!')
        image_count += 1

cap.release()
cv2.destroyAllWindows()
