from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPool2D, BatchNormalization
from keras.optimizers import Adam
from keras.regularizers import l2  # 新增：L2正则化
import params
def build_model():
    """构建CNN模型（添加正则化+批归一化，提升泛化能力）"""
    l2_reg = 0.001
    model = Sequential()
    # 第一层：卷积+批归一化+池化+Dropout
    model.add(Conv2D(filters=16, kernel_size=(3, 3), padding="Same",
                     activation="relu", kernel_regularizer=l2(l2_reg),
                     input_shape=(params.IMG_SIZE, params.IMG_SIZE, 3)))
    model.add(BatchNormalization())
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Dropout(0.2))

    # 第二层：卷积+批归一化+池化+Dropout
    model.add(Conv2D(filters=32, kernel_size=(3, 3), padding="Same",
                     activation="relu", kernel_regularizer=l2(l2_reg)))
    model.add(BatchNormalization())
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # 第三层：卷积+批归一化+池化+Dropout
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding="Same",
                     activation="relu", kernel_regularizer=l2(l2_reg)))
    model.add(BatchNormalization())
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Dropout(0.3))

    # 全连接层：降低神经元数量+正则化+Dropout
    model.add(Flatten())
    model.add(Dense(256, activation="relu", kernel_regularizer=l2(l2_reg)))  # 512→256，减少参数
    model.add(BatchNormalization())
    model.add(Dropout(0.4))  # 适度Dropout
    model.add(Dense(params.NUM_CLASSES, activation="softmax"))

    # 优化器：降低初始学习率
    optimizer = Adam(learning_rate=params.LEARNING_RATE, beta_1=params.BETA_1, beta_2=params.BETA_2)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
    return model