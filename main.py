# main.py
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import sys

# Check for optional dependencies
try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("Warning: OpenCV not available. Some features may be limited.")

try:
    import pygame

    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("Warning: Pygame not available.")


class HandwrittenCharRecognizer:
    def __init__(self):
        self.model = None
        self.history = None
        self.num_classes = 10  # For MNIST digits
        self.input_shape = (28, 28, 1)
        self.class_names = [str(i) for i in range(10)]

    def load_mnist_data(self):
        """Load MNIST dataset for digit recognition"""
        print("Loading MNIST dataset...")
        try:
            (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

            # Normalize pixel values to [0, 1]
            x_train = x_train.astype("float32") / 255.0
            x_test = x_test.astype("float32") / 255.0

            # Reshape images to have a single channel
            x_train = np.expand_dims(x_train, -1)
            x_test = np.expand_dims(x_test, -1)

            # Convert class vectors to binary class matrices
            y_train = keras.utils.to_categorical(y_train, self.num_classes)
            y_test = keras.utils.to_categorical(y_test, self.num_classes)

            return (x_train, y_train), (x_test, y_test)

        except Exception as e:
            print(f"Error loading MNIST data: {e}")
            return None, None

    def create_cnn_model(self):
        """Create a CNN model for character recognition"""
        model = keras.Sequential([
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu",
                          input_shape=self.input_shape),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation="softmax"),
        ])

        model.compile(
            loss="categorical_crossentropy",
            optimizer="adam",
            metrics=["accuracy"]
        )

        return model

    def train_model(self, epochs=5, batch_size=128):
        """Train the CNN model"""
        try:
            # Load data
            data = self.load_mnist_data()
            if data[0] is None:
                return False

            (x_train, y_train), (x_test, y_test) = data

            # Create model
            self.model = self.create_cnn_model()

            print(f"Training model for {epochs} epochs...")

            # Train model with progress callback
            self.history = self.model.fit(
                x_train, y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_split=0.1,
                verbose=1
            )

            # Evaluate model
            score = self.model.evaluate(x_test, y_test, verbose=0)
            print(f"Test loss: {score[0]:.4f}")
            print(f"Test accuracy: {score[1]:.4f}")

            return True

        except Exception as e:
            print(f"Error during training: {e}")
            return False

    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available. Train the model first.")
            return

        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

            # Plot accuracy
            ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
            ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
            ax1.set_title('Model Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy')
            ax1.legend()

            # Plot loss
            ax2.plot(self.history.history['loss'], label='Training Loss')
            ax2.plot(self.history.history['val_loss'], label='Validation Loss')
            ax2.set_title('Model Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()

            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Error plotting history: {e}")

    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        try:
            # Load and preprocess image
            img = Image.open(image_path).convert('L')  # Convert to grayscale
            img = img.resize((28, 28))  # Resize to MNIST format
            img_array = np.array(img) / 255.0  # Normalize

            # Invert colors if background is dark (MNIST has white digits on black background)
            if np.mean(img_array) < 0.5:  # If image is mostly dark
                img_array = 1.0 - img_array

            img_array = img_array.reshape(1, 28, 28, 1)  # Reshape for model

            return img_array

        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None

    def predict_image(self, image_path):
        """Predict a single image"""
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None, None

        try:
            # Preprocess image
            img_array = self.preprocess_image(image_path)
            if img_array is None:
                return None, None

            # Make prediction
            prediction = self.model.predict(img_array, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction)

            return predicted_class, confidence

        except Exception as e:
            print(f"Error during prediction: {e}")
            return None, None

    def save_model(self, filepath):
        """Save the trained model"""
        if self.model is None:
            print("No model to save. Train the model first.")
            return False

        try:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
            return True
        except Exception as e:
            print(f"Error saving model: {e}")
            return False

    def load_model(self, filepath):
        """Load a pre-trained model"""
        try:
            self.model = keras.models.load_model(filepath)
            print(f"Model loaded from {filepath}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False


class DrawingApp:
    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.root = tk.Tk()
        self.root.title("Handwritten Digit Recognizer")
        self.root.geometry("600x550")
        self.root.resizable(False, False)

        self.setup_ui()

    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_label = ttk.Label(self.root, text="Handwritten Digit Recognizer",
                                font=("Arial", 16, "bold"))
        title_label.pack(pady=10)

        # Instructions
        instruction_label = ttk.Label(self.root,
                                      text="Draw a digit (0-9) in the white area below",
                                      font=("Arial", 10))
        instruction_label.pack(pady=5)

        # Drawing canvas with border
        canvas_frame = ttk.Frame(self.root, relief="solid", borderwidth=1)
        canvas_frame.pack(pady=10)

        self.canvas = tk.Canvas(canvas_frame, width=280, height=280,
                                bg="white", cursor="cross")
        self.canvas.pack(padx=1, pady=1)

        # Bind mouse events
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset)

        # Buttons frame
        button_frame = ttk.Frame(self.root)
        button_frame.pack(pady=10)

        # Recognize button
        recognize_btn = ttk.Button(button_frame, text="Recognize",
                                   command=self.recognize_drawing)
        recognize_btn.grid(row=0, column=0, padx=5)

        # Clear button
        clear_btn = ttk.Button(button_frame, text="Clear",
                               command=self.clear_canvas)
        clear_btn.grid(row=0, column=1, padx=5)

        # Load image button
        load_btn = ttk.Button(button_frame, text="Load Image",
                              command=self.load_image)
        load_btn.grid(row=0, column=2, padx=5)

        # Result frame
        result_frame = ttk.Frame(self.root)
        result_frame.pack(pady=10, fill="x", padx=20)

        self.result_label = ttk.Label(result_frame, text="Draw a digit above",
                                      font=("Arial", 14, "bold"),
                                      foreground="blue")
        self.result_label.pack()

        # Training section
        train_frame = ttk.LabelFrame(self.root, text="Model Training", padding=10)
        train_frame.pack(pady=10, fill="x", padx=20)

        # Epochs selection
        epochs_frame = ttk.Frame(train_frame)
        epochs_frame.pack(pady=5)

        epochs_label = ttk.Label(epochs_frame, text="Training Epochs:")
        epochs_label.grid(row=0, column=0, padx=5)

        self.epochs_var = tk.StringVar(value="5")
        epochs_spinbox = ttk.Spinbox(epochs_frame, from_=1, to=50,
                                     textvariable=self.epochs_var, width=8)
        epochs_spinbox.grid(row=0, column=1, padx=5)

        # Training buttons
        train_btn_frame = ttk.Frame(train_frame)
        train_btn_frame.pack(pady=5)

        train_btn = ttk.Button(train_btn_frame, text="Train Model",
                               command=self.train_model)
        train_btn.grid(row=0, column=0, padx=5)

        plot_btn = ttk.Button(train_btn_frame, text="Plot History",
                              command=self.plot_history)
        plot_btn.grid(row=0, column=1, padx=5)

        save_btn = ttk.Button(train_btn_frame, text="Save Model",
                              command=self.save_model)
        save_btn.grid(row=0, column=2, padx=5)

        load_btn = ttk.Button(train_btn_frame, text="Load Model",
                              command=self.load_model)
        load_btn.grid(row=0, column=3, padx=5)

        # Status label
        self.status_label = ttk.Label(self.root, text="Ready",
                                      font=("Arial", 9),
                                      foreground="green")
        self.status_label.pack(pady=5)

        # Initialize drawing variables
        self.last_x, self.last_y = None, None
        self.line_width = 15
        self.drawing = False

    def paint(self, event):
        """Draw on canvas"""
        self.drawing = True
        if self.last_x and self.last_y:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                    width=self.line_width, fill="black",
                                    capstyle=tk.ROUND, smooth=tk.TRUE)
        self.last_x = event.x
        self.last_y = event.y

    def reset(self, event):
        """Reset last coordinates"""
        self.last_x, self.last_y = None, None

    def clear_canvas(self):
        """Clear the drawing canvas"""
        self.canvas.delete("all")
        self.result_label.config(text="Draw a digit above")
        self.drawing = False

    def recognize_drawing(self):
        """Recognize the drawn digit"""
        if not self.drawing:
            messagebox.showinfo("Info", "Please draw a digit first.")
            return

        if self.recognizer.model is None:
            messagebox.showwarning("Warning", "Model not trained. Please train the model first.")
            return

        self.status_label.config(text="Recognizing...")
        self.root.update()

        try:
            # Save canvas as image
            self.canvas.postscript(file="drawing.eps", colormode="color")
            img = Image.open("drawing.eps")
            img.save("drawing.png", "png")

            # Predict
            predicted_class, confidence = self.recognizer.predict_image("drawing.png")

            if predicted_class is not None:
                # Display result
                self.result_label.config(
                    text=f"Predicted: {predicted_class} (Confidence: {confidence:.2%})"
                )
                self.status_label.config(text="Recognition completed")
            else:
                self.result_label.config(text="Recognition failed")
                self.status_label.config(text="Error during recognition")

        except Exception as e:
            messagebox.showerror("Error", f"Recognition failed: {e}")
            self.status_label.config(text="Recognition error")

    def load_image(self):
        """Load an image file for recognition"""
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")]
        )

        if file_path:
            try:
                # Display the image
                img = Image.open(file_path)
                img.thumbnail((280, 280))
                self.clear_canvas()

                # Convert to PhotoImage for canvas
                tk_img = ImageTk.PhotoImage(img)
                self.canvas.create_image(140, 140, image=tk_img)
                self.canvas.image = tk_img  # Keep a reference
                self.drawing = True

                # Predict
                self.status_label.config(text="Recognizing...")
                self.root.update()

                predicted_class, confidence = self.recognizer.predict_image(file_path)

                if predicted_class is not None:
                    self.result_label.config(
                        text=f"Predicted: {predicted_class} (Confidence: {confidence:.2%})"
                    )
                    self.status_label.config(text="Recognition completed")
                else:
                    self.result_label.config(text="Recognition failed")
                    self.status_label.config(text="Error during recognition")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
                self.status_label.config(text="Error loading image")

    def train_model(self):
        """Train the model with specified epochs"""
        try:
            epochs = int(self.epochs_var.get())
            if epochs <= 0:
                raise ValueError("Epochs must be positive")

            # Show training in progress
            self.status_label.config(text="Training in progress...")
            self.result_label.config(text="Training...")
            self.root.update()

            # Train model
            success = self.recognizer.train_model(epochs=epochs)

            if success:
                self.result_label.config(text="Training completed!")
                self.status_label.config(text="Training completed successfully")
                messagebox.showinfo("Success", "Model training completed successfully!")
            else:
                self.result_label.config(text="Training failed")
                self.status_label.config(text="Training failed")
                messagebox.showerror("Error", "Model training failed. Check console for details.")

        except ValueError as e:
            messagebox.showerror("Error", f"Invalid epochs value: {e}")
            self.status_label.config(text="Invalid input")

    def plot_history(self):
        """Plot training history"""
        if self.recognizer.history is None:
            messagebox.showwarning("Warning", "No training history available. Train the model first.")
            return

        self.recognizer.plot_training_history()

    def save_model(self):
        """Save the trained model"""
        if self.recognizer.model is None:
            messagebox.showwarning("Warning", "No model to save. Train the model first.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".h5",
            filetypes=[("H5 files", "*.h5"), ("All files", "*.*")]
        )

        if file_path:
            success = self.recognizer.save_model(file_path)
            if success:
                messagebox.showinfo("Success", f"Model saved to {file_path}")
            else:
                messagebox.showerror("Error", "Failed to save model")

    def load_model(self):
        """Load a pre-trained model"""
        file_path = filedialog.askopenfilename(
            filetypes=[("H5 files", "*.h5"), ("All files", "*.*")]
        )

        if file_path:
            success = self.recognizer.load_model(file_path)
            if success:
                messagebox.showinfo("Success", f"Model loaded from {file_path}")
                self.status_label.config(text="Model loaded successfully")
            else:
                messagebox.showerror("Error", "Failed to load model")

    def run(self):
        """Run the application"""
        self.root.mainloop()


def main():
    print("Starting Handwritten Digit Recognizer...")
    print("=" * 50)

    # Create recognizer
    recognizer = HandwrittenCharRecognizer()

    # Check if pre-trained model exists
    model_path = "mnist_model.h5"
    if os.path.exists(model_path):
        print("Loading pre-trained model...")
        if recognizer.load_model(model_path):
            print("Model loaded successfully!")
        else:
            print("Failed to load pre-trained model.")
    else:
        print("No pre-trained model found. You can train a new model using the UI.")

    print("=" * 50)

    # Create and run the application
    app = DrawingApp(recognizer)
    app.run()


if __name__ == "__main__":
    main()