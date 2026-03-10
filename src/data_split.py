from tensorflow.keras.datasets import cifar10
import numpy as np
import os

def split_cifar_data(num_clients=5, save_path='data/'):
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    os.makedirs(save_path, exist_ok=True)
    client_data_size = len(x_train) // num_clients

    for i in range(num_clients):
        start = i * client_data_size
        end = (i + 1) * client_data_size
        np.save(os.path.join(save_path, f'client_{i+1}_x.npy'), x_train[start:end])
        np.save(os.path.join(save_path, f'client_{i+1}_y.npy'), y_train[start:end])

    np.save(os.path.join(save_path, 'x_test.npy'), x_test)
    np.save(os.path.join(save_path, 'y_test.npy'), y_test)

    print(f" Data split into {num_clients} clients successfully!")

if __name__ == "__main__":
    split_cifar_data()
