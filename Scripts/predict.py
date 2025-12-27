"""from Scripts.preprocess import *
import tensorflow as tf
import numpy as np
import cv2 # type: ignore

class_names = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor"]

test_path = 'data/Testing'

class PredictTestData:
    def __init__(self, base_dir, model_path):
        self.test_dir = base_dir
        self.model = tf.keras.models.load_model(model_path)
        self.cropper = CropImage()
        config = ImageConfig()
        self.img_size = config.IMG_SIZE
      
    def predict(self, img):
        if isinstance(img, str):
            img = self.cropper.preprocess(img)   
        else:
            img = self.cropper.crop_img(img)
            img = cv2.resize(img, self.img_size)
            img = tf.keras.applications.vgg16.preprocess_input(img)
            img = np.expand_dims(img, axis=0)

        pred = self.model.predict(img)[0]
        idx = np.argmax(pred)
        print(f"prediction : {class_names[idx]} --- confidence : {pred[idx]:.2f}")

if __name__ == "__main__":
    model_path = 'models/brain_tumor_model.keras'
    predict_data = PredictTestData('D:/brain_tumor_multiclass/data/Testing', model_path)     
    predict_data.predict('D:/brain_tumor_multiclass/data/Testing/no_tumor/image.jpg')"""