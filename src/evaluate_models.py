import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

(_, _), (x_test, y_test) = cifar10.load_data()
x_test = x_test.astype('float32') / 255.0
y_test = y_test.flatten() 

client_models_path = "models/client_models"
global_model_path = "models/global/global_model_federated.h5"

def evaluate_model(model_path, model_name):
    if not os.path.exists(model_path):
        print(f"⚠️ {model_name} not found, skipping.")
        return None

    model = load_model(model_path)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"{model_name}: Accuracy = {acc*100:.2f}%")
    return acc * 100

def evaluate_all_models():
    accuracies = {}

    for i in range(1, 6):
        path = os.path.join(client_models_path, f"client_{i}.h5")
        acc = evaluate_model(path, f"Client {i}")
        if acc:
            accuracies[f"Client {i}"] = acc

    global_acc = evaluate_model(global_model_path, "🌍 Global Model")
    if global_acc:
        accuracies["Global Model"] = global_acc

    return accuracies

if __name__ == "__main__":
    accuracies = evaluate_all_models()

    print("\n Model Comparison:")
    for name, acc in accuracies.items():
        print(f"{name:15s} --> {acc:.2f}%")


    plt.figure(figsize=(8, 5))
    plt.bar(accuracies.keys(), accuracies.values(), color=['skyblue'] * 5 + ['lightgreen'])
    plt.title("Federated Learning Model Comparison (CIFAR-10)")
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()
