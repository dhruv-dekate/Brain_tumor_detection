import os
import cv2 #type: ignore
import imutils #type: ignore
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore

class ImageConfig:
    IMG_SIZE = (224,224)
    BATCH_SIZE = 32
    
class DatasetCleaner:
    def remove_corrupt_img(self, dataset_path):
        for root, _, files in os.walk(dataset_path):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    img = Image.open(file_path)
                    img.verify()
                except:
                    print(f'Removing corrupt image : {file_path}')
                    os.remove(file_path)
        print("Dataset cleaning completed....")

class CropImage:
    def crop_img(self, img):
        # ensure ndarray uint8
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

        crop = cv2.resize(crop, ImageConfig.IMG_SIZE)
        return crop

    def preprocess(self, img_path, target_size= ImageConfig.IMG_SIZE):
        img = tf.keras.preprocessing.image.load_img(img_path, target_size= ImageConfig.IMG_SIZE)
        img = tf.keras.preprocessing.image.img_to_array(img)

        croped_img = self.crop_img(img)
        croped_img = cv2.resize(croped_img, target_size)

        img = np.expand_dims(croped_img, axis =0)
        img = preprocess_input(img)

        return img 

class DataGenerator:
    def __init__(self, base_dir, config):
        self.base_dir = base_dir
        self.batch_size= config.BATCH_SIZE
        self.img_size= config.IMG_SIZE

    def create_generator(self):
        cropper = CropImage()

        def custom_preprocessor(img):
            img = cropper.crop_img(img)
            img = cv2.resize(img, self.img_size)
            return preprocess_input(img)

        traingen = ImageDataGenerator(
            preprocessing_function=custom_preprocessor,
            rotation_range=15,
            horizontal_flip=True,
            validation_split=0.2   
        )
        valgen = ImageDataGenerator(
             preprocessing_function=custom_preprocessor,
            validation_split=0.2   
        )
        train_ds = traingen.flow_from_directory(
            self.base_dir,
            target_size = self.img_size,
            batch_size = self.batch_size,
            subset = 'training',
            class_mode='categorical',

        )
        val_ds = valgen.flow_from_directory(
            self.base_dir,
            target_size = self.img_size,
            batch_size = self.batch_size,
            subset = 'validation',
            class_mode='categorical',

        )
        return train_ds, val_ds 