import os
import tensorflow as tf
from Scripts.preprocess import *
from tensorflow.keras.applications import VGG16  #type: ignore

layers = tf.keras.layers


class ModelBuilder:
    def build(self):
        base_model = VGG16(weights="imagenet",
                            include_top=False,
                            input_shape=(224, 224, 3))
        base_model.trainable = False

        model = tf.keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(4, activation='softmax')
        ])
        model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        
        return model
    
class Trainer:
    def __init__(self, base_dir):
        self.base_dir = base_dir
        self.model = ModelBuilder().build()
        config = ImageConfig()
        factory = DataGenerator(base_dir, config)
        self.train_ds, self.val_ds = factory.create_generator()

    def train(self):
        callback = tf.keras.callbacks.EarlyStopping(
            patience=5,
            verbose=1,
            restore_best_weights=True,
            monitor='val_loss'
        )
        self.model.fit(
            self.train_ds,
            validation_data=self.val_ds,
            epochs=25,
            callbacks=[callback]
        )

    def save_model(self):
        os.makedirs('models', exist_ok=True)
        self.model.save('models/brain_tumor_model.keras')

if __name__ == '__main__':
    trainer = Trainer(base_dir='D:/brain_tumor_multiclass/data/Training')
    trainer.train()
    trainer.save_model()