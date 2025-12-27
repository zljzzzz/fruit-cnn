import numpy as np
import os
import warnings
import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint  # 新增回调函数
import params
import dataset
import model
import run

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"成功配置GPU显存增长模式，可用GPU数：{len(gpus)}")
    except RuntimeError as e:
        print(f"GPU配置失败：{e}")

warnings.filterwarnings('ignore')
np.random.seed(1234)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

if not os.path.exists("./saved_models"):
    os.makedirs("./saved_models")

# 加载数据生成器
train_generator, val_generator, test_generator = dataset.get_data_generator()
print(f"训练集样本数：{train_generator.samples}")
print(f"验证集样本数：{val_generator.samples}")
print(f"测试集样本数：{test_generator.samples}")

cnn_model = model.build_model()

early_stopping = EarlyStopping(
    monitor='val_accuracy',
    patience=15,             # 15轮不提升则停止
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,  # 学习率减半
    patience=8,
    min_lr=1e-6,  # 最小学习率
    verbose=1
)

# 3. 模型保存：保存每轮最佳模型
model_checkpoint = ModelCheckpoint(
    "./saved_models/best_fruit_model.h5",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)


callbacks = [early_stopping, reduce_lr, model_checkpoint]
history = cnn_model.fit(
    train_generator,
    epochs=params.EPOCHS,
    validation_data=val_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_steps=val_generator.samples // val_generator.batch_size,
    workers=0,
    use_multiprocessing=False,
    verbose=1,
    max_queue_size=1,
    callbacks=callbacks
)

# 可视化训练结果
run.plot_accuracy(history)
best_model = tf.keras.models.load_model("./saved_models/best_fruit_model.h5")
def evaluate_model_with_generator(model, test_generator):
    """评估生成器数据"""
    loss, accuracy = model.evaluate(test_generator, verbose=0)
    print(f"\n【最佳模型】测试集评估结果：")
    print(f"损失值：{loss:.4f}")
    print(f"准确率：{accuracy:.4f} ({accuracy*100:.2f}%)")
    # 混淆矩阵
    y_pred = model.predict(test_generator, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = test_generator.classes
    run.plot_confusion_matrix(y_true, y_pred_classes, "Test Set Confusion Matrix (Best Model)")

# 用最佳模型评估
evaluate_model_with_generator(best_model, test_generator)