import os
import tensorflow as tf
from Scripts.preprocess import *
from tensorflow.keras.applications import VGG16  #type: ignore

layers = tf.keras.layers

class ModelBuild:
    @staticmethod
    def build_model(train_ds, val_ds):
        base = tf.keras.applications.VGG16(
            weights="imagenet",
            include_top=False,
            input_shape=(224,224,3)
        )

        base.trainable = False

        model = tf.keras.Sequential([
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(4, activation="softmax")
        ])

        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=25,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
            verbose=1
        )
        return model

    @staticmethod
    def save_model(model, folder_path, name):
        os.makedirs(folder_path, exist_ok=True)
        model_save_path = os.path.join(folder_path,f'{name}_model.keras')
        model.save(model_save_path)

if __name__ =="__main__":
    model_builder = ModelBuild()
    config = ImageConfig()
    
    factory = DataGenerator("data/Training", config)
    train_ds, val_ds = factory.create_generator()

    model = model_builder.build_model(train_ds, val_ds)

    ModelBuild.save_model(model, "models",'brain_tumor')

      
