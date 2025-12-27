import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import params

def train_model(model, train_generator, val_generator):
    """训练模型"""
    history = model.fit(
        train_generator,
        epochs=params.EPOCHS,
        validation_data=val_generator,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        validation_steps=val_generator.samples // val_generator.batch_size,
        workers=0,
        use_multiprocessing=False,
        verbose=1,
        max_queue_size=1
    )
    return history

def plot_accuracy(history):
    """绘制准确率曲线"""
    acc_key = "val_accuracy" if "val_accuracy" in history.history else "val_acc"
    plt.plot(history.history[acc_key], color="r", label="val_acc")
    plt.plot(history.history["accuracy"], color="b", label="train_acc")
    plt.title("Accuracy Graph")
    plt.xlabel("number of epochs")
    plt.ylabel("accuracy")
    plt.legend()
    plt.grid()
    plt.show()

def plot_confusion_matrix(y_true, y_pred_classes, title="Confusion Matrix"):
    """绘制混淆矩阵"""
    conf_mat = confusion_matrix(y_true, y_pred_classes)
    f, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(conf_mat, annot=True, fmt='.0f', cmap="Blues")
    ax.set_xticklabels(params.FRUIT_NAMES)
    ax.set_yticklabels(params.FRUIT_NAMES)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

def evaluate_model(model, x_val, y_val, X_test, Y_test):
    """旧评估逻辑（保留）"""
    y_pred = model.predict(x_val)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_val, axis=1)
    plot_confusion_matrix(y_true, y_pred_classes, "Validation Set Confusion Matrix")

    y_pred2 = model.predict(X_test)
    y_pred_classes2 = np.argmax(y_pred2, axis=1)
    y_true2 = np.argmax(Y_test, axis=1)
    plot_confusion_matrix(y_true2, y_pred_classes2, "Test Set Confusion Matrix")