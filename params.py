# 路径参数
# 路径参数（适配你的实际目录结构）
TRAIN_DIRECTORY = "./data/train/"  # 对应123456/data/train/
TEST_DIRECTORY = "./data/test/"    # 对应123456/data/test/

# 类别参数
CLASSES = ["apple","banana","kiwi","Grape", "Orange", "Strawberry"]
CLASSES2 = ["apple","banana","kiwi","Grape", "Orange", "Strawberry"]
FRUIT_NAMES = ["apple","banana","kiwi","Grape", "Orange", "Strawberry"]

# 图像参数
IMG_SIZE = 64

# 训练参数
NUM_CLASSES = 6
EPOCHS = 150
BATCH_SIZE = 8
VAL_SPLIT = 0.2
RANDOM_STATE = 42
LEARNING_RATE = 0.0005
BETA_1 = 0.9
BETA_2 = 0.999