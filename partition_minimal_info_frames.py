from pathlib import Path

import shutil

import cv2
import numpy as np

main_dirs = [
    Path("data/bastion/train/"),
    Path("data/bastion/test/")
]

for main_dir in main_dirs:
    bastion_types = [
        "bridge",
        "housing",
        "stables",
        "treasure"
    ]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    for bastion_type in bastion_types:
        dir = main_dir / bastion_type

        for frame in sorted(dir.iterdir()):
            image = cv2.imread(frame)
            height, width, _ = image.shape
            image = image[int(height * 0.25):int(height * 0.75), int(width * 0.25):int(width * 0.75)]

            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            invalid = False

            result = np.mean(image)
            if result > 90:
                invalid = True

            image = clahe.apply(image)

            result = cv2.Canny(image, 50, 150).mean()
            if result < 15:
                invalid = True

            if invalid:
                shutil.move(frame, f"data/bastion/test/unknown/{str(frame).split("/")[-1]}")
                print(frame, f"data/bastion/test/unknown/{str(frame).split("/")[-1]}")
