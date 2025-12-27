import os
import cv2 #type: ignore
import imutils #type: ignore
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input #type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator #type: ignore

class ImageConfig:
    IMG_SIZE = (224,224)
    BATCH_SIZE = 32

class CropImage:
    def crop_img(self, img):
        if not isinstance(img, np.ndarray):
            img = np.array(img)
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        _, thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        thresh = cv2.erode(thresh, None, iterations=2)

        cnts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)

        if not cnts:
            return img

        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        crop = img[y:y+h, x:x+w]

        if crop.size == 0:
            return img

        return cv2.resize(crop, ImageConfig.IMG_SIZE)

class DataGenerator:
    def __init__(self, base_dir, config):
        self.base_dir = base_dir
        self.batch_size = config.BATCH_SIZE
        self.img_size = config.IMG_SIZE

    def create_generator(self):
        cropper = CropImage()

        def custom_preprocess(img):
            img = cropper.crop_img(img)
            img = cv2.resize(img, self.img_size)
            return preprocess_input(img)

        traingen = ImageDataGenerator(
            preprocessing_function=custom_preprocess,
            rotation_range=15,
            horizontal_flip=True,
            validation_split=0.2
        )

        valgen = ImageDataGenerator(
            preprocessing_function=custom_preprocess,
            validation_split=0.2
        )

        train = traingen.flow_from_directory(
            self.base_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            subset="training",
            class_mode="categorical",
            seed=42
        )

        val = valgen.flow_from_directory(
            self.base_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            subset="validation",
            class_mode="categorical",
            seed=42
        )

        return train, val
