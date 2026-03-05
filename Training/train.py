from ultralytics import YOLO

# 1. Загружаем предобученную модель (фундамент)
model = YOLO("yolo11n.pt")

# 2. Запускаем обучение
results = model.train(
    data="data.yaml",     # твой файл со ссылками на фото
    epochs=50,            # для часа в Colab хватит 30-50 эпох
    imgsz=640,            # стандартный размер
    device='cpu',             # использовать GPU
    plots=True            # построить графики для презентации
)