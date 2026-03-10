from tensorflow.keras import layers, models
import numpy as np
import os

def build_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def train_client_model(client_id, data_path='data/', epochs=3):
    x_path = os.path.join(data_path, f'client_{client_id}_x.npy')
    y_path = os.path.join(data_path, f'client_{client_id}_y.npy')

    if not os.path.exists(x_path) or not os.path.exists(y_path):
        print(f" Skipping Client {client_id}: Missing dataset files.")
        return None

    x_train = np.load(x_path)
    y_train = np.load(y_path)

    print(f"\n Training model for Client {client_id} on {len(x_train)} samples...")
    model = build_model()

    history = model.fit(x_train, y_train, epochs=epochs, batch_size=64, verbose=1)

    os.makedirs("models/client_models", exist_ok=True)
    model.save(f"models/client_models/client_{client_id}.h5")

    print(f"Client {client_id} model saved successfully!\n")
    return history.history

if __name__ == "__main__":
    total_clients = 5
    print(" Starting training for all clients...\n")

    for cid in range(1, total_clients + 1):
        try:
            train_client_model(client_id=cid, epochs=3)
        except Exception as e:
            print(f" Error training Client {cid}: {e}")

    print(" All client trainings completed!")
