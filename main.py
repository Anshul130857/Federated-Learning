# federated_learning.py
import numpy as np
import os
from tensorflow.keras.models import load_model, clone_model, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam

def create_model():
    """Create the base CNN model"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(10, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def federated_averaging(client_weights, client_data_sizes):
    """Weighted averaging of client model weights"""
    total_samples = sum(client_data_sizes)
    client_weights_normalized = [size / total_samples for size in client_data_sizes]
    
    n_layers = len(client_weights[0])
    avg_weights = []
    
    for layer_idx in range(n_layers):
        weighted_layer = np.zeros_like(client_weights[0][layer_idx])
        for client_idx, client_weight in enumerate(client_weights):
            contribution = client_weight[layer_idx] * client_weights_normalized[client_idx]
            weighted_layer += contribution
        avg_weights.append(weighted_layer)
    
    return avg_weights

def train_federated(num_clients=5, num_rounds=5, epochs_per_round=3):
    """
    Proper federated learning with multiple rounds
    
    Args:
        num_clients: Number of clients
        num_rounds: Number of federated learning rounds
        epochs_per_round: How many epochs each client trains per round
    """
    
    print(f" Starting Federated Learning")
    print(f"   Clients: {num_clients}")
    print(f"   Rounds: {num_rounds}")
    print(f"   Epochs per round: {epochs_per_round}\n")

    x_test = np.load('data/x_test.npy')
    y_test = np.load('data/y_test.npy')

    global_model = create_model()
 
    global_accuracies = []
    
    for round_num in range(num_rounds):
        print(f"\n{'='*60}")
        print(f" ROUND {round_num + 1}/{num_rounds}")
        print(f"{'='*60}")
        
        client_weights = []
        client_data_sizes = []
        
        for client_id in range(1, num_clients + 1):
            print(f"\n🔹 Training Client {client_id}...")

            x_train = np.load(f'data/client_{client_id}_x.npy')
            y_train = np.load(f'data/client_{client_id}_y.npy')

            client_model = create_model()
            client_model.set_weights(global_model.get_weights())

            history = client_model.fit(
                x_train, y_train,
                epochs=epochs_per_round,
                batch_size=32,
                verbose=0,
                validation_split=0.1
            )
            
            client_weights.append(client_model.get_weights())
            client_data_sizes.append(len(x_train))
            
            print(f"   ✓ Client {client_id} trained - Final loss: {history.history['loss'][-1]:.4f}")
 
        print(f"\n  Aggregating weights from {num_clients} clients...")
        aggregated_weights = federated_averaging(client_weights, client_data_sizes)
        global_model.set_weights(aggregated_weights)
       
        loss, accuracy = global_model.evaluate(x_test, y_test, verbose=0)
        global_accuracies.append(accuracy)
        
        print(f"\n Global Model Performance:")
        print(f"   Loss: {loss:.4f}")
        print(f"   Accuracy: {accuracy*100:.2f}%")
        
        os.makedirs('models/checkpoints', exist_ok=True)
        global_model.save(f'models/checkpoints/global_round_{round_num+1}.h5')
    
    os.makedirs('models/global', exist_ok=True)
    global_model.save('models/global/global_model_federated.h5')
    
    print(f"\n{'='*60}")
    print(f" Federated Learning Complete!")
    print(f"{'='*60}")
    print(f"\n Accuracy Progress:")
    for i, acc in enumerate(global_accuracies):
        print(f"   Round {i+1}: {acc*100:.2f}%")
    
    print(f"\n✓ Final model saved to: models/global/global_model_federated.h5")
    print(f"   Final Accuracy: {global_accuracies[-1]*100:.2f}%")

if __name__ == "__main__":
  
    train_federated(
        num_clients=5,
        num_rounds=10,  
        epochs_per_round=3
    )