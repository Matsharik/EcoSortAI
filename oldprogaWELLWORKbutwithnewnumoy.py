import tkinter as tk
from tkinter import font
from tkinter import colorchooser
from tkinter import messagebox
import customtkinter as ctk
import cv2
import sys
import os
import random
import ultralytics
from PIL import Image, ImageTk
import torch
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading
import json
import time
from collections import deque

# pip install numpy==1.26.4 cpuinfo
# pip install tqdm pandas torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu для cpu

'''torch.serialization.add_safe_globals([ultralytics.nn.tasks.DetectionModel])
torch.serialization.add_safe_globals([torch.nn.modules.activation.SiLU])
torch.serialization.add_safe_globals([torch.nn.modules.container.Sequential])
torch.serialization.add_safe_globals([ultralytics.nn.modules.block.C2f])
torch.serialization.add_safe_globals([ultralytics.nn.modules.conv.Conv])
torch.serialization.add_safe_globals([torch.nn.modules.container.ModuleList])
torch.serialization.add_safe_globals([torch.nn.modules.conv.Conv2d])
torch.serialization.add_safe_globals([ultralytics.nn.modules.block.Bottleneck])
torch.serialization.add_safe_globals([ultralytics.nn.modules.block.SPPF])
torch.serialization.add_safe_globals([torch.nn.modules.batchnorm.BatchNorm2d])
torch.serialization.add_safe_globals([torch.nn.modules.pooling.MaxPool2d])
torch.serialization.add_safe_globals([torch.nn.modules.upsampling.Upsample])
torch.serialization.add_safe_globals([ultralytics.nn.modules.conv.Concat])
torch.serialization.add_safe_globals([ultralytics.nn.modules.head.Detect])
torch.serialization.add_safe_globals([ultralytics.nn.modules.block.DFL])
torch.serialization.add_safe_globals([ultralytics.nn.tasks.DetectionModel])
torch.serialization.add_safe_globals([ultralytics.utils.IterableSimpleNamespace])
torch.serialization.add_safe_globals([ultralytics.utils.loss.v8DetectionLoss])
torch.serialization.add_safe_globals([torch.nn.modules.loss.BCEWithLogitsLoss])'''

if getattr(sys, 'frozen', False):
    best7_pt_path = os.path.join(sys._MEIPASS, "pages/model7/best.pt")
    yolo7_path = os.path.join(sys._MEIPASS, "pages/model7/yolov8.yaml")
    yolo_path = os.path.join(sys._MEIPASS, "pages/yolov8.yaml")
    best_pt_path = os.path.join(sys._MEIPASS, "pages/best.pt")
    coco_path = os.path.join(sys._MEIPASS, "pages/coco.txt")
    coco7_path = os.path.join(sys._MEIPASS, "pages/coco7.txt")
    img_path = os.path.join(sys._MEIPASS, "image63(1).png")
    ico_path = os.path.join(sys._MEIPASS, "rrf.ico")
else:
    best7_pt_path = "pages/model7/best.pt"
    yolo7_path = "pages/model7/yolov8.yaml"
    yolo_path = "pages/yolov8.yaml"
    best_pt_path = "pages/best.pt"
    coco_path = "pages/coco.txt"
    coco7_path = "pages/coco7.txt"
    img_path = "image63(1).png"
    ico_path = "rrf.ico"

root = ctk.CTk()

modelnamme = '0'
width = 0
speed = 0
plastGroup = tk.IntVar()
paperGroup = tk.IntVar()

redOneg = False
greenOneg = False
brownOneg = False
alls = False

ctk.set_appearance_mode("light")  # "dark" или "light"
ctk.set_default_color_theme("green")


class Page(tk.Frame):
    def __init__(self, *args, **kwargs):
        tk.Frame.__init__(self, *args, **kwargs)

    def show(self):
        self.lift()


class Page1(Page):
    def __init__(self, *args, **kwargs):
        Page.__init__(self, *args, **kwargs)

        label = tk.Label(self, text="Определить мусор с конвейера", font=head_font)
        label.place(x=45, y=30, anchor='nw')

        label8 = tk.Label(self, text="Десятки объектов одновременно будут обводиться разными цветами и помечаться как "
                                     "пластик, бумага, стекло и алюминий.", font=text_font, wraplength=1150,
                          justify="left")
        label8.place(x=45, y=100, anchor='nw')

        label9 = tk.Label(self, text="Выберите модель:", font=underTxt_font)
        label9.place(x=45, y=180, anchor='nw')

        ########################################

        def change_dropdown_modelName():
            global modelnamme
            modelnamme = tkvar.get()

        tkvar = tk.StringVar(root)

        choices = ['МусорДетект v6 - 100 эпох - 8 классов - 0 запретов',
                   'МусорДетект v7 - 120 эпох - 8 классов - 1 запрет']
        tkvar.set('МусорДетект v7 - 120 эпох - 8 классов - 1 запрет')

        dropdown = tk.OptionMenu(self, tkvar, *choices)
        dropdown.place(x=45, y=220, anchor='nw')

        tkvar.trace('w', change_dropdown_modelName)

        ####################################

        label10 = tk.Label(self, text="Настройки запретов и цветов", font=head_font)
        label10.place(x=45, y=260, anchor='nw')

        label11 = tk.Label(self,
                           text="Пластиковые бутылки перерабатываются по крупным партиям. Вы можете выбрать запретные "
                                "цвета PET бутылок ниже:",
                           font=text_font, wraplength=1150, justify="left")
        label11.place(x=45, y=330, anchor='nw')

        var1 = tk.IntVar()
        check1 = tk.Checkbutton(self, text="Алый", variable=var1)
        check1.place(x=45, y=410, anchor='nw')

        var2 = tk.IntVar()
        check2 = tk.Checkbutton(self, text="Ядовито-салатовый", variable=var2)
        check2.place(x=45, y=440, anchor='nw')

        var24 = tk.IntVar()
        check24 = tk.Checkbutton(self, text="Коричневый", variable=var24)
        check24.place(x=45, y=470, anchor='nw')

        # work here!!! Чему будет равен var24? Что можно хранить глобально? Как подписаться на изменения? Переделать
        # bool в int?

        var3 = tk.IntVar()
        check3 = tk.Checkbutton(self, text="Все, кроме синих и белых бутылок", variable=var3)
        check3.place(x=45, y=500, anchor='nw')

        label12 = tk.Label(self, text="Настройки вашей сортировочной линии", font=head_font)
        label12.place(x=45, y=530, anchor='nw')

        def validate_width(input7):
            global width
            # Проверка, является ли введенное значение числом
            try:
                float(input7)
                width = float(input7)
                return True
            except ValueError:
                messagebox.showerror("Ошибка", "Введите число")
                return False

        def validate_speed(input8):
            global speed
            # Проверка, является ли введенное значение числом
            try:
                float(input8)
                speed = float(input8)
                return True
            except ValueError:
                messagebox.showerror("Ошибка", "Введите число")
                return False

        label13 = tk.Label(self, text="Ширина конвейера, см", font=underTxt_font)
        label13.place(x=45, y=595, anchor='nw')

        self.entry1 = tk.Entry(self, validate="key")
        self.entry1['validatecommand'] = (self.register(validate_width), '%P')
        self.entry1.place(x=45, y=625, anchor='nw')

        label14 = tk.Label(self, text="Скорость конвейера, см/с", font=underTxt_font)
        label14.place(x=45, y=655, anchor='nw')

        self.entry2 = tk.Entry(self, validate="key")
        self.entry2['validatecommand'] = (self.register(validate_speed), '%P')
        self.entry2.place(x=45, y=685, anchor='nw')

        ###################################

        ###################################

        global plastGroup
        check4 = tk.Checkbutton(self, text="Объединять все виды пластика в пластик", variable=plastGroup)
        check4.place(x=45, y=715, anchor='nw')

        global paperGroup
        check5 = tk.Checkbutton(self, text="Объединять бумагу и картон в бумагу", variable=paperGroup)
        check5.place(x=45, y=735, anchor='nw')

        def checker1():
            return float(self.entry1.get())

        def checker2():
            return float(self.entry2.get())


class Page2(Page):
    def __init__(self, *args, **kwargs):
        Page.__init__(self, *args, **kwargs)
        label15 = tk.Label(self, text="Статистика линии", font=head_font)
        label15.place(x=45, y=30, anchor='nw')


class Page11(Page):
    def __init__(self, *args, **kwargs):
        Page.__init__(self, *args, **kwargs)

        label16 = tk.Label(self, text="Выберите минимальную уверенность для показа выделений", font=underTxt_font)
        label16.place(x=45, y=30, anchor='nw')

        slider = tk.Scale(self, from_=0, to=80, orient='horizontal', length=400, resolution=1)
        slider.place(x=45, y=55, anchor='nw')

        label17 = tk.Label(self, text="Мы рекомендуем указать 40-50%.", font=underTxt_font)
        label17.place(x=45, y=95, anchor='nw')

        label18 = tk.Label(self, text="Запуск программы", font=head_font)
        label18.place(x=45, y=180, anchor='nw')

        label19 = tk.Label(self, text="Важно! Вам необходимо установить камеру над конвейером.", font=text_font)
        label19.place(x=45, y=255, anchor='nw')

        label20 = tk.Label(self, text="Если все готово, нажмите START", font=text_font)
        label20.place(x=45, y=295, anchor='nw')

        ########################################

        def on_button_click():
            global coco7_path
            global coco_path
            global yolo_path
            global yolo7_path

            my_file = open(coco7_path, "r")
            tocjna = slider.get()

            global modelnamme
            global plastGroup
            global paperGroup

            if modelnamme == 'МусорДетект v6 - 100 эпох - 8 классов - 0 запретов':
                my_file = open(coco_path, "r")
            if modelnamme == 'МусорДетект v7 - 120 эпох - 8 классов - 1 запрет':
                my_file = open(coco7_path, "r")

            # reading the file
            data = my_file.read()
            # replacing end splitting the text | when newline ('\n') is seen.
            class_list = data.split("\n")
            my_file.close()

            # print(class_list)

            # Generate random colors for class list
            detection_colors = []
            for i in range(len(class_list)):
                r = random.randint(0, 255)
                g = random.randint(0, 255)
                b = random.randint(0, 255)
                detection_colors.append((b, g, r))

            sobaka = 0
            model = YOLO(yolo_path).load(best_pt_path)
            end = 0
            #############################

            if modelnamme == 'МусорДетект v6 - 100 эпох - 8 классов - 0 запретов':
                model = YOLO(yolo_path).load(best_pt_path)
                sobaka = 1
            if modelnamme == 'МусорДетект v7 - 120 эпох - 8 классов - 2 запрета':
                model = YOLO(yolo7_path).load(best7_pt_path)
                sobaka = 2

            screen_width2 = root.winfo_screenwidth()
            screen_height2 = root.winfo_screenheight()

            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, screen_width2)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, screen_height2)

            while True:
                ret, img = cap.read()

                if not ret:
                    break

                heightIMG = img.shape[0]
                widthIMG = img.shape[1]

                # Вычисляем координаты центра изображения
                center_img_x = widthIMG / 2
                center_img_y = heightIMG / 2

                # Predict on image
                detect_params = model.predict(source=[img], conf=0.45, save=False)

                # Convert tensor array to numpy
                DP = detect_params[0].numpy()
                # print(DP)

                if len(DP) != 0:
                    for i in range(len(detect_params[0])):
                        # print(i)

                        boxes = detect_params[0].boxes
                        box = boxes[i]  # returns one box
                        clsID = box.cls.numpy()[0]
                        conf = box.conf.numpy()[0]
                        bb = box.xyxy.numpy()[0]

                        # Координаты верхнего левого угла
                        x1 = int(bb[0])
                        y1 = int(bb[1])

                        # Координаты нижнего правого угла
                        x2 = int(bb[2])
                        y2 = int(bb[3])

                        show = True

                        # Вычисляем координаты центра
                        center_x = x1 + (x2 - x1) / 2
                        center_y = y1 + (y2 - y1) / 2

                        if sobaka == 2 and int(clsID) == 8:
                            show = False

                        if int(clsID) == 0:
                            # Вычисляем средний цвет внутри области
                            object_area = img[int(bb[1]):int(bb[3]), int(bb[0]):int(bb[2])]

                            # Определяем цвет фона
                            background_color = np.array([128, 128, 128])  # Темно-серый цвет в формате BGR
                            color_tolerance = 30  # Допустимое отклонение от цвета фона

                            # Создаем маску для пикселей объекта, цвет которых отличается от цвета фона
                            mask = np.all(np.abs(object_area - background_color) > color_tolerance, axis=-1)

                            # Вычисляем средний цвет объекта, исключая пиксели фона
                            average_color = cv2.mean(object_area, mask=mask.astype(np.uint8))[:3]

                            def closest_color(average_colo, col):
                                average_color_np = np.array(average_colo)
                                min_distance = float('inf')
                                closes_color = (90, 114, 171)

                                for color in col:
                                    color_np = np.array(color)
                                    distance = np.linalg.norm(color_np - average_color_np)

                                    if distance < min_distance:
                                        min_distance = distance
                                        closes_color = color
                                return closes_color

                            colors = [(61, 166, 26), (212, 0, 5), (67, 54, 44), (147, 155, 159),
                                      (90, 114, 171)]  # цвета запретные и хорошие: салатовый, красный, коричневый,
                            # белый, синий

                            finallity = closest_color(average_color, colors)
                            global greenOneg
                            global redOneg
                            global brownOneg
                            global alls

                            if (finallity == (61, 166, 26) and greenOneg) or (
                                    finallity == (212, 0, 5) and redOneg) or (  # work here
                                    finallity == (61, 166, 26) and alls) or (
                                    finallity == (67, 54, 44) and brownOneg) or (
                                    finallity == (212, 0, 5) and alls) or (
                                    finallity == (67, 54, 44) and alls):
                                show = False

                        if show:
                            cv2.rectangle(
                                img,
                                (int(bb[0]), int(bb[1])),
                                (int(bb[2]), int(bb[3])),
                                detection_colors[int(clsID)],
                                3,
                            )
                        if show:
                            if tocjna <= (conf * 100):
                                # Display class name and confidence
                                font3 = cv2.FONT_HERSHEY_SIMPLEX
                                global width
                                cv2.putText(
                                    img,
                                    str(round((center_img_x - center_x) * width / root.winfo_screenwidth())) + "cm by "
                                                                                                               "x; "
                                    + str(
                                        round((center_img_y - center_y) * width / root.winfo_screenheight())) + "cm "
                                                                                                                "by y",
                                    (int(bb[0]), int(bb[3]) + 10),
                                    font3,
                                    0.5,
                                    (255, 255, 255),
                                    2,
                                )

                                if 4 <= int(clsID) <= 5:
                                    if paperGroup.get() == 1:
                                        cv2.putText(
                                            img,
                                            "Paper" + " " + "{:.1f}%".format(conf * 100),
                                            (int(bb[0]), int(bb[1]) - 10),
                                            font3,
                                            0.64,
                                            (255, 255, 255),
                                            2,
                                        )
                                    else:
                                        cv2.putText(
                                            img,
                                            class_list[int(clsID)] + " " + "{:.1f}%".format(conf * 100),
                                            (int(bb[0]), int(bb[1]) - 10),
                                            font3,
                                            0.64,
                                            (255, 255, 255),
                                            2,
                                        )

                                if 0 <= int(clsID) <= 3:
                                    if plastGroup.get() == 1:
                                        cv2.putText(
                                            img,
                                            "Plastic" + " " + "{:.1f}%".format(conf * 100),
                                            (int(bb[0]), int(bb[1]) - 10),
                                            font3,
                                            0.64,
                                            (255, 255, 255),
                                            2,
                                        )
                                    else:
                                        cv2.putText(
                                            img,
                                            class_list[int(clsID)] + " " + "{:.1f}%".format(conf * 100),
                                            (int(bb[0]), int(bb[1]) - 10),
                                            font3,
                                            0.64,
                                            (255, 255, 255),
                                            2,
                                        )

                                if 6 <= int(clsID) <= 7:
                                    cv2.putText(
                                        img,
                                        class_list[int(clsID)] + " " + "{:.1f}%".format(conf * 100),
                                        (int(bb[0]), int(bb[1]) - 10),
                                        font3,
                                        0.64,
                                        (255, 255, 255),
                                        2,
                                    )

                cv2.imshow('Video', img)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()

        ########################################

        button45 = tk.Button(self, text="START", bg="#FE4B4B", fg="white", bd=0, command=on_button_click, height=3,
                             width=20, font=("Arial", 20))
        button45.place(x=45, y=350, anchor='nw')


class MainView(tk.Frame):
    def __init__(self, *args, **kwargs):
        tk.Frame.__init__(self, *args, **kwargs)
        p1 = Page1(self)
        p2 = Page2(self)
        p11 = Page11(self)

        buttonFrame = tk.Frame(self, bg='#4FCF4B')
        container = tk.Frame(self, bg='#4FCF4B')
        buttonFrame.pack(side="left", fill="y", expand=False)
        container.pack(side="right", fill="both", expand=True)

        p1.place(in_=container, x=0, y=0, relwidth=1, relheight=1)
        p2.place(in_=container, x=0, y=0, relwidth=1, relheight=1)
        p11.place(in_=container, x=0, y=0, relwidth=1, relheight=1)

        b1 = tk.Button(buttonFrame, text="Определить мусор с конвейера", font=button_font, command=p1.lift)
        b11 = tk.Button(buttonFrame, text="Запуск программы", font=button_font, command=p11.lift)
        b2 = tk.Button(buttonFrame, text="Личный кабинет", font=button_font, command=p2.lift)

        b1.pack(side="top", anchor='w')
        b2.pack(side="top", anchor='w')
        b11.pack(side="top", anchor='w')

        global img_path

        image_path = img_path  # Укажите путь к вашему изображению
        image2 = Image.open(image_path)
        photo = ImageTk.PhotoImage(image2)
        label34 = tk.Label(buttonFrame, image=photo)
        label34.place(x=0, y=150, anchor='nw')

        p1.show()


# Шрифты для CTk (кортежи)
head_font = ("Arial", 36, "bold")
text_font = ("Arial", 20)
underTxt_font = ("Arial", 14)
button_font = ("Arial", 16)

screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()

root.geometry(f"{screen_width}x{screen_height}")
root.title("Эко-Сорт ИИ")
#root.iconbitmap(ico_path) # test only
root.resizable(False, False)

main_view = MainView(root)  # Создание экземпляра MainView
main_view.pack(side="top", fill="both", expand=True)  # Добавление MainView в главное окно

root.mainloop()

'''import tkinter as tk
import customtkinter as ctk  # pip install customtkinter
from tkinter import messagebox
import cv2
import sys
import os
import random
from ultralytics import YOLO
from PIL import Image, ImageTk
import torch
import numpy as np

# Настройки внешнего вида
ctk.set_appearance_mode("dark")  # "dark" или "light"
ctk.set_default_color_theme("blue")

# --- Логика путей (оставляем без изменений) ---
if getattr(sys, 'frozen', False):
    base_path = sys._MEIPASS
else:
    base_path = "."

best7_pt_path = os.path.join(base_path, "pages/model7/best.pt")
yolo7_path = os.path.join(base_path, "pages/model7/yolov8.yaml")
yolo_path = os.path.join(base_path, "pages/yolov8.yaml")
best_pt_path = os.path.join(base_path, "pages/best.pt")
coco_path = os.path.join(base_path, "pages/coco.txt")
coco7_path = os.path.join(base_path, "pages/coco7.txt")
img_path = os.path.join(base_path, "image63(1).png")
ico_path = os.path.join(base_path, "rrf.ico")

# --- Глобальные переменные ---
root = ctk.CTk()  # Используем CTk вместо tk.Tk
modelnamme = '0'
width = 0
speed = 0
plastGroup = tk.IntVar()
paperGroup = tk.IntVar()

redOneg = False
greenOneg = False
brownOneg = False
alls = False

# Шрифты для CTk (кортежи)
head_font = ("Arial", 36, "bold")
text_font = ("Arial", 16)
underTxt_font = ("Arial", 14)
button_font = ("Arial", 16)


class Page(ctk.CTkFrame):
    def __init__(self, *args, **kwargs):
        ctk.CTkFrame.__init__(self, *args, **kwargs)

    def show(self):
        self.lift()


class Page1(Page):
    def __init__(self, *args, **kwargs):
        Page.__init__(self, *args, **kwargs)

        label = ctk.CTkLabel(self, text="Определить мусор с конвейера", font=head_font)
        label.place(x=45, y=30, anchor='nw')

        label8 = ctk.CTkLabel(self,
                              text="Десятки объектов одновременно будут обводиться разными цветами и помечаться как пластик, бумага, стекло и алюминий.",
                              font=text_font, wraplength=800, justify="left")
        label8.place(x=45, y=100, anchor='nw')

        label9 = ctk.CTkLabel(self, text="Выберите модель:", font=underTxt_font)
        label9.place(x=45, y=180, anchor='nw')

        def change_dropdown_modelName(choice):
            global modelnamme
            modelnamme = choice

        choices = ['МусорДетект v6 - 100 эпох - 8 классов - 0 запретов',
                   'МусорДетект v7 - 120 эпох - 8 классов - 1 запрет']

        dropdown = ctk.CTkOptionMenu(self, values=choices, command=change_dropdown_modelName, width=400)
        dropdown.set('МусорДетект v7 - 120 эпох - 8 классов - 1 запрет')
        dropdown.place(x=45, y=220, anchor='nw')

        label10 = ctk.CTkLabel(self, text="Настройки запретов и цветов", font=head_font)
        label10.place(x=45, y=270, anchor='nw')

        label11 = ctk.CTkLabel(self,
                               text="Пластиковые бутылки перерабатываются по крупным партиям. Выберите запретные цвета PET:",
                               font=text_font, wraplength=800, justify="left")
        label11.place(x=45, y=330, anchor='nw')

        self.var1 = tk.IntVar()
        check1 = ctk.CTkCheckBox(self, text="Алый", variable=self.var1)
        check1.place(x=45, y=380, anchor='nw')

        self.var2 = tk.IntVar()
        check2 = ctk.CTkCheckBox(self, text="Ядовито-салатовый", variable=self.var2)
        check2.place(x=45, y=410, anchor='nw')

        self.var24 = tk.IntVar()
        check24 = ctk.CTkCheckBox(self, text="Коричневый", variable=self.var24)
        check24.place(x=45, y=440, anchor='nw')

        self.var3 = tk.IntVar()
        check3 = ctk.CTkCheckBox(self, text="Все, кроме синих и белых бутылок", variable=self.var3)
        check3.place(x=45, y=470, anchor='nw')

        label12 = ctk.CTkLabel(self, text="Настройки линии", font=head_font)
        label12.place(x=45, y=510, anchor='nw')

        def validate_width(P):
            global width
            if P == "": return True
            try:
                width = float(P)
                return True
            except:
                return False

        def validate_speed(P):
            global speed
            if P == "": return True
            try:
                speed = float(P)
                return True
            except:
                return False

        label13 = ctk.CTkLabel(self, text="Ширина конвейера, см", font=underTxt_font)
        label13.place(x=45, y=570, anchor='nw')

        vcmd_w = (self.register(validate_width), '%P')
        self.entry1 = ctk.CTkEntry(self, validate="key", validatecommand=vcmd_w)
        self.entry1.place(x=45, y=600, anchor='nw')

        label14 = ctk.CTkLabel(self, text="Скорость конвейера, см/с", font=underTxt_font)
        label14.place(x=45, y=640, anchor='nw')

        vcmd_s = (self.register(validate_speed), '%P')
        self.entry2 = ctk.CTkEntry(self, validate="key", validatecommand=vcmd_s)
        self.entry2.place(x=45, y=670, anchor='nw')

        global plastGroup, paperGroup
        check4 = ctk.CTkCheckBox(self, text="Объединять виды пластика", variable=plastGroup)
        check4.place(x=250, y=600, anchor='nw')

        check5 = ctk.CTkCheckBox(self, text="Объединять бумагу и картон", variable=paperGroup)
        check5.place(x=250, y=630, anchor='nw')


class Page2(Page):
    def __init__(self, *args, **kwargs):
        Page.__init__(self, *args, **kwargs)
        label15 = ctk.CTkLabel(self, text="Статистика линии", font=head_font)
        label15.place(x=45, y=30, anchor='nw')


class Page11(Page):
    def __init__(self, *args, **kwargs):
        Page.__init__(self, *args, **kwargs)

        label16 = ctk.CTkLabel(self, text="Минимальная уверенность (%)", font=underTxt_font)
        label16.place(x=45, y=30, anchor='nw')

        self.slider = ctk.CTkSlider(self, from_=0, to=80, number_of_steps=80, width=400)
        self.slider.set(45)
        self.slider.place(x=45, y=65, anchor='nw')

        label18 = ctk.CTkLabel(self, text="Запуск программы", font=head_font)
        label18.place(x=45, y=180, anchor='nw')

        label19 = ctk.CTkLabel(self, text="Установите камеру над конвейером.", font=text_font)
        label19.place(x=45, y=255, anchor='nw')

        def on_button_click():
            global coco7_path, coco_path, yolo_path, best_pt_path, width

            tocjna = self.slider.get()

            # Логика выбора файлов
            current_coco = coco7_path if "v7" in modelnamme else coco_path

            with open(current_coco, "r") as f:
                class_list = f.read().split("\n")

            detection_colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in
                                class_list]

            model = YOLO(yolo_path).load(best_pt_path)  # Упрощено для примера

            cap = cv2.VideoCapture(0)
            while True:
                ret, img = cap.read()
                if not ret: break

                results = model.predict(source=[img], conf=tocjna / 100, save=False)

                # Отрисовка (упрощенная логика из вашего кода)
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        b = box.xyxy[0].cpu().numpy()
                        c = box.cls
                        conf = box.conf

                        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
                        cv2.putText(img, f"{model.names[int(c)]} {float(conf):.2f}", (int(b[0]), int(b[1]) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                cv2.imshow('Detector', img)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

            cap.release()
            cv2.destroyAllWindows()

        button45 = ctk.CTkButton(self, text="START", fg_color="#FE4B4B", hover_color="#C13B3B",
                                 command=on_button_click, height=60, width=250, font=("Arial", 24, "bold"))
        button45.place(x=45, y=330, anchor='nw')


class MainView(ctk.CTkFrame):
    def __init__(self, *args, **kwargs):
        ctk.CTkFrame.__init__(self, *args, **kwargs)

        self.container = ctk.CTkFrame(self)
        self.container.pack(side="right", fill="both", expand=True)

        self.p1 = Page1(self.container)
        self.p2 = Page2(self.container)
        self.p11 = Page11(self.container)

        self.p1.place(x=0, y=0, relwidth=1, relheight=1)
        self.p2.place(x=0, y=0, relwidth=1, relheight=1)
        self.p11.place(x=0, y=0, relwidth=1, relheight=1)

        buttonframe = ctk.CTkFrame(self, width=300, corner_radius=0)
        buttonframe.pack(side="left", fill="y")

        b1 = ctk.CTkButton(buttonframe, text="Детектор", font=button_font, command=self.p1.lift)
        b1.pack(pady=10, padx=10, fill="x")

        b11 = ctk.CTkButton(buttonframe, text="Запуск", font=button_font, command=self.p11.lift)
        b11.pack(pady=10, padx=10, fill="x")

        b2 = ctk.CTkButton(buttonframe, text="Личный кабинет", font=button_font, command=self.p2.lift)
        b2.pack(pady=10, padx=10, fill="x")

        # Загрузка логотипа
        try:
            my_image = ctk.CTkImage(light_image=Image.open(img_path), size=(200, 200))
            label34 = ctk.CTkLabel(buttonframe, image=my_image, text="")
            label34.pack(side="bottom", pady=20)
        except:
            pass

        self.p1.show()


# --- Запуск ---
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
root.geometry(f"{screen_width}x{screen_height}")
root.title("Эко-Сорт ИИ")

main_view = MainView(root)
main_view.pack(side="top", fill="both", expand=True)

root.mainloop()'''
