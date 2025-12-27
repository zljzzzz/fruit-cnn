from keras_preprocessing.image import ImageDataGenerator
import params

def get_data_generator():
    """分批读取数据（优化数据增强，适配150轮训练）"""
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        validation_split=params.VAL_SPLIT,
        rotation_range=15,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=False,
        shear_range=0.1,
        fill_mode='nearest'
    )
    test_datagen = ImageDataGenerator(rescale=1. / 255)

    # 训练集生成器
    train_generator = train_datagen.flow_from_directory(
        params.TRAIN_DIRECTORY,
        target_size=(params.IMG_SIZE, params.IMG_SIZE),
        batch_size=params.BATCH_SIZE,
        class_mode='categorical',
        classes=params.CLASSES,
        subset='training',
        shuffle=True
    )

    # 验证集生成器
    val_generator = train_datagen.flow_from_directory(
        params.TRAIN_DIRECTORY,
        target_size=(params.IMG_SIZE, params.IMG_SIZE),
        batch_size=params.BATCH_SIZE,
        class_mode='categorical',
        classes=params.CLASSES,
        subset='validation',
        shuffle=False
    )
    # 测试集生成器
    test_generator = test_datagen.flow_from_directory(
        params.TEST_DIRECTORY,
        target_size=(params.IMG_SIZE, params.IMG_SIZE),
        batch_size=params.BATCH_SIZE,
        class_mode='categorical',
        classes=params.CLASSES2,
        shuffle=False
    )
    return train_generator, val_generator, test_generator