"""Open the webcam as the tools want it: 640x480 at 30 frames a second, on Linux also in dim light.

    capture = camera.open_camera("0")   # the number of a camera, or a video file

On Linux, most webcams halve their frame rate in a dim room (*exposure auto priority*: they
expose longer instead of keeping the rate), and a fast punch then blurs and loses the pose. It is
switched off over V4L2, as in the guidelines of the games (distilled-experience, 5.5); where that
fails, the camera works as it is.
"""

import fcntl
import os
import struct
import sys

import cv2

VIDIOC_S_CTRL = 0xC008561C  # _IOWR('V', 28, struct v4l2_control)
V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903


def keep_full_frame_rate(device):
    """Switch off the exposure auto priority of the V4L2 device (e.g., /dev/video0); never throws."""
    try:
        fd = os.open(device, os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)))
        return True
    except OSError:
        return False  # NOTE: Not every camera has the control; it works without it.
    finally:
        os.close(fd)


def open_camera(source, width=640, height=480, fps=30):
    """The capture of the camera number `source` (a string of digits), or of a video file."""
    linux = sys.platform.startswith("linux")
    if not source.isdigit():
        return cv2.VideoCapture(source)
    capture = cv2.VideoCapture(int(source), cv2.CAP_V4L2 if linux else cv2.CAP_ANY)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    # NOTE: After the format: setting it may reset the controls.
    if linux and capture.isOpened():
        keep_full_frame_rate(f"/dev/video{source}")
    return capture
