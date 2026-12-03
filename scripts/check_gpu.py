"""Verify the TensorFlow install and whether a GPU is usable. Run: python scripts/check_gpu.py"""

import platform
import time

import tensorflow as tf

print(f"Python     : {platform.python_version()}")
print(f"TensorFlow : {tf.__version__}")
print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        details = tf.config.experimental.get_device_details(gpu)
        print(f"GPU found  : {details.get('device_name', gpu.name)}")
else:
    print("GPU found  : NONE -> TensorFlow will use the CPU")
    if platform.system() == "Windows":
        print("Note: TensorFlow >= 2.11 has no native Windows GPU support.\n"
              "      For GPU use WSL2 (pip install tensorflow[and-cuda]) or\n"
              "      Python 3.10 + tensorflow==2.10 + CUDA 11.2 + cuDNN 8.1.")

device = "/GPU:0" if gpus else "/CPU:0"
with tf.device(device):
    a = tf.random.normal((2048, 2048))
    tf.matmul(a, a)  # warm-up
    start = time.time()
    for _ in range(10):
        b = tf.matmul(a, a)
    _ = b.numpy()
print(f"10 x 2048^2 matmul on {device}: {time.time() - start:.3f} s")
