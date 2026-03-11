import customtkinter as ctk
import cv2
from PIL import Image
from ultralytics import YOLO
import threading
import json
import time
import sys
import os
from collections import deque
import random
import numpy as np
import easyocr
import json
import pyttsx3
import threading
from gtts import gTTS
import os
from pygame import mixer


class EcoSortVoice:
    def __init__(self):
        # Инициализация движка
        self.engine = pyttsx3.init()
        # Настройка скорости речи (чуть медленнее для четкости)
        self.engine.setProperty('rate', 150)
        # Выбор голоса (обычно 0 - мужской, 1 - женский)
        voices = self.engine.getProperty('voices')
        self.engine.setProperty('voice', voices[0].id)

    def speak(self, text):
        # Запуск в отдельном потоке, чтобы экран не фризило
        threading.Thread(target=self._say, args=(text,), daemon=True).start()

    def _say(self, text):
        self.engine.say(text)
        self.engine.runAndWait()


class EcoSortApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.slider_var = ctk.IntVar(value=45)
        self.slider_var2 = ctk.IntVar(value=20)
        # --- Логика путей (frozen/else) ---
        if getattr(sys, 'frozen', False):
            base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
            self.best7_pt_path = os.path.join(base_path, "pages/model7/best.pt")
            self.yolo7_path = os.path.join(base_path, "pages/model7/yolov8.yaml")
            self.yolo_path = os.path.join(base_path, "pages/yolov8.yaml")
            self.best_pt_path = os.path.join(base_path, "pages/best.pt")
            self.coco_path = os.path.join(base_path, "pages/coco.txt")
            self.coco7_path = os.path.join(base_path, "pages/coco7.txt")
            self.img_path = os.path.join(base_path, "image63(1).png")
            self.ico_path = os.path.join(base_path, "rrf.ico")
        else:
            self.best7_pt_path = "pages/model7/best.pt"
            self.yolo7_path = "pages/model7/yolov8.yaml"
            self.yolo_path = "pages/yolov8.yaml"
            self.best_pt_path = "pages/best.pt"
            self.coco_path = "pages/coco.txt"
            self.coco7_path = "pages/coco7.txt"
            self.img_path = "image63(1).png"
            self.ico_path = "rrf.ico"

        self.current_coco = self.coco7_path  # Значение по умолчанию
        self.current_model_path = self.best7_pt_path
        self.model_inner_type = 2

        # --- Группировка и фильтры---
        self.plastGroup = ctk.IntVar(value=0)
        self.paperGroup = ctk.IntVar(value=0)

        # Физические константы линии
        self.width_val = 60.0  # Ширина конвейера в см
        self.speed_val = 0.5  # Скорость ленты в м/с
        self.frame_count = 0

        self.last_alert_time = 0

        # Линия отстрела (по умолчанию 80% ширины)
        self.line_x_pc = 0.80
        self.reader = easyocr.Reader(['en', 'ru'], gpu=False)
        print("OCR Engine loaded successfully!")
        # 1. Голосовой движок
        self.voice = EcoSortVoice()
        # 2. Флаг затора (для дашборда)
        self.any_jam = False
        try:
            with open('trash_db.json', 'r', encoding='utf-8') as f:
                self.brand_db = json.load(f)
            print("База брендов успешно загружена.")
        except FileNotFoundError:
            print("Ошибка: файл trash_db.json не найден. Создаю пустую базу.")
            self.brand_db = {}
        except json.JSONDecodeError:
            print("Ошибка: trash_db.json имеет неверный формат.")
            self.brand_db = {}

        # Фильтры цветов (False = разрешено, True = запрещено/негатив)
        self.green_neg = ctk.BooleanVar(value=False)
        self.red_neg = ctk.BooleanVar(value=False)
        self.brown_neg = ctk.BooleanVar(value=False)
        self.alls_neg = ctk.BooleanVar(value=False)

        self.category_to_id = {
            "PET": 0,
            "HDPE": 1,
            "LDPE": 2,
            "PP": 3,
            "Cardboard": 4,
            "Paper": 5,
            "Glass": 6,
            "Aluminium": 7,
            "EggPlast": 8
        }

        self.id_to_category = {
            0: "PET",
            1: "HDPE",
            2: "LDPE",
            3: "PP",
            4: "Cardboard",
            5: "Paper",
            6: "Glass",
            7: "Aluminium",
            8: "EggPlast"
        }

        self.counts = {
            "PET": 0,
            "HDPE": 0,
            "LDPE": 0,
            "PP": 0,
            "Cardboard": 0,
            "Paper": 0,
            "Glass": 0,
            "Aluminium": 0,
            "EggPlast": 0
        }

        # Иконка приложения
        try:
            self.iconbitmap(self.ico_path)
        except:
            pass  # На Linux иконки ставятся иначе, пропустим для стабильности

        self.counter = 0
        self.title("ЭКО-СОРТ ИИ 2.0 | Control Center")
        self.geometry("1980x1080")
        ctk.set_appearance_mode("dark")

        # --- Настройки ИИ ---
        self.model = YOLO("pages/model7/best.pt")
        self.history = {}  # Для логики "3 кадра" {id: deque([class1, class2, class3])} и одноразового подсчета
        self.running = True

        # --- Интерфейс ---
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)

        #placeholder = Image.new("RGB", (1520, 980), (0, 0, 0))
        #self.img_tk = ctk.CTkImage(light_image=placeholder, size=(1520, 980))
        self.img_tk = None
        self.video_label = ctk.CTkLabel(self, text="Ожидание камеры...", text_color="white")
        self.video_label.grid(row=0, column=0, padx=0, pady=0, sticky="n")

        # Панель управления и логов
        self.sidebar = ctk.CTkFrame(self, width=300, corner_radius=0)  # Задай нужную ширину в пикселях
        self.sidebar.grid(row=0, column=1, sticky="nsew")
        self.sidebar.grid_propagate(False)  # КРИТИЧНО: панель не будет расширяться под текст

        self.settings_frame = ctk.CTkScrollableFrame(self.sidebar, label_text="НАСТРОЙКИ ЛИНИИ")
        self.settings_frame.pack(pady=10, padx=10, fill="both", expand=True)

        # 1. Выбор модели (Dropdown)
        self.model_var = ctk.StringVar(value="v7 - 120 эпох")
        self.model_menu = ctk.CTkOptionMenu(self.settings_frame,
                                            values=["v6 - 100 эпох", "v7 - 120 эпох"],
                                            variable=self.model_var,
                                            command=self.change_model_callback)
        self.model_menu.pack(pady=10, padx=10)

        # 2. Запреты цветов (Чекбоксы)
        self.red_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(self.settings_frame, text="Алый", variable=self.red_var).pack(anchor="w", padx=10)

        self.brown_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(self.settings_frame, text="Коричневый", variable=self.brown_var).pack(anchor="w", padx=10)

        self.green_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(self.settings_frame, text="Ядовито-салатовый", variable=self.green_var).pack(anchor="w", padx=10)

        self.alls_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(self.settings_frame, text="Все, кроме белых и синих", variable=self.alls_var).pack(anchor="w", padx=10)

        # --- Ввод ШИРИНЫ ---
        ctk.CTkLabel(self.settings_frame, text="Ширина конвейера (см):").pack(anchor="w", padx=10, pady=(10, 0))
        self.width_entry = ctk.CTkEntry(self.settings_frame, placeholder_text="60")
        self.width_entry.insert(0, "60")  # Сразу ставим значение, чтобы не было пусто
        self.width_entry.pack(pady=5, padx=10, fill="x")
        self.width_entry.bind("<KeyRelease>", lambda e: self.update_params())

        # --- Ввод СКОРОСТИ ---
        ctk.CTkLabel(self.settings_frame, text="Скорость ленты (м/с):").pack(anchor="w", padx=10, pady=(10, 0))
        self.speed_entry = ctk.CTkEntry(self.settings_frame, placeholder_text="0.5")
        self.speed_entry.insert(0, "0.5")
        self.speed_entry.pack(pady=5, padx=10, fill="x")
        self.speed_entry.bind("<KeyRelease>", lambda e: self.update_params())

        # Настройки объемов (в литрах)
        self.tank1_max_vol = ctk.DoubleVar(value=1000.0)  # Бак 1 (Пластик)
        self.tank2_max_vol = ctk.DoubleVar(value=500.0)  # Бак 2 (Металл)

        # Поля ввода в панель настроек
        ctk.CTkLabel(self.settings_frame, text="Объем бака 1 (л):").pack(pady=(10, 0))
        self.entry_t1 = ctk.CTkEntry(self.settings_frame, textvariable=self.tank1_max_vol)
        self.entry_t1.pack(pady=5)

        ctk.CTkLabel(self.settings_frame, text="Объем бака 2 (л):").pack(pady=(10, 0))
        self.entry_t2 = ctk.CTkEntry(self.settings_frame, textvariable=self.tank2_max_vol)
        self.entry_t2.pack(pady=5)

        # Переменные статистики
        self.stats = {
            "current_vol1": 0.0,
            "current_vol2": 0.0,
            "total_mass": 0.0,
            "total_profit": 0.0
        }

        # Метка вывода в левом нижнем углу
        self.stats_label = ctk.CTkLabel(self,
                                        text="Статистика: ожидания...",
                                        justify="left",
                                        font=("Roboto", 14),
                                        anchor="w")
        self.stats_label.place(relx=0.02, rely=0.98, anchor="sw")

        # --- Настройка уверенности ---
        self.slider_label = ctk.CTkLabel(self.settings_frame,
                                         text=f"УВЕРЕННОСТЬ: {self.slider_var.get()}%",
                                         font=("Consolas", 12))
        self.slider_label.pack(pady=(10, 0), padx=10, anchor="w")

        self.slider = ctk.CTkSlider(self.settings_frame,
                                    from_=40,
                                    to=99,
                                    variable=self.slider_var,
                                    command=self.update_slider_label)  # Добавим обновление текста
        self.slider.pack(pady=(0, 10), padx=10, fill="x")

        # --- Настройка уверенности 2 ---
        self.slider_label2 = ctk.CTkLabel(self.settings_frame,
                                         text=f"ПРОВЕРЯТЬ БРЕНД ОТ: {self.slider_var2.get()}%",
                                         font=("Consolas", 12))
        self.slider_label2.pack(pady=(10, 0), padx=10, anchor="w")

        self.slider2 = ctk.CTkSlider(self.settings_frame,
                                    from_=0,
                                    to=100,
                                    variable=self.slider_var2,
                                    command=self.update_slider_label2)  # Добавим обновление текста
        self.slider2.pack(pady=(0, 10), padx=10, fill="x")

        # 4. Группировка (Switch - это выглядит современнее чекбокса)
        self.group_plastic = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(self.settings_frame, text="Группировать пластик", variable=self.group_plastic).pack(pady=10,
                                                                                                          padx=10)

        self.group_paper = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(self.settings_frame, text="Группировать бумагу и картон", variable=self.group_paper).pack(pady=10,
                                                                                                                padx=10)

        self.status_label = ctk.CTkLabel(self.sidebar, text="СТАТУС: СИСТЕМА ГОТОВА", text_color="green",
                                         font=("Arial", 14, "bold"))
        self.status_label.pack(pady=10)

        self.count_label = ctk.CTkLabel(self.sidebar, text="ОБЪЕКТОВ: 0", font=("Consolas", 24))
        self.count_label.pack(pady=10, padx=20, fill="x")

        self.log_box = ctk.CTkTextbox(self.sidebar, width=230, height=700, font=("Consolas", 12), fg_color="#1a1a1a")
        self.log_box.pack(pady=10, padx=15, fill="both", expand=True)
        self.log_box.configure(state="disabled")  # <--- Добавь эту строку

        self.btn_stop = ctk.CTkButton(self.sidebar, text="ОСТАНОВИТЬ", fg_color="red", command=self.stop_app)
        self.btn_stop.pack(pady=20)

        # Запуск потока обработки
        self.thread = threading.Thread(target=self.video_worker, daemon=True)
        self.thread.start()

    def change_model_callback(self, choice):
        # Логика model_inner_type из старого кода
        if "v6" in choice:
            self.model_inner_type = 1
            self.current_model_path = self.best_pt_path
            self.current_coco = self.coco_path
        else:
            self.model_inner_type = 2
            self.current_model_path = self.best7_pt_path
            self.current_coco = self.coco7_path

        # Перезагружаем модель YOLO "на лету"
        self.model = YOLO(self.current_model_path)
        print(f"Модель переключена на: {choice}")


    def speak_cool(self, text):
        tts = gTTS(text=text, lang='en')
        tts.save("jam.mp3")
        mixer.init()
        mixer.music.load("jam.mp3")
        mixer.music.play()

    def update_economics(self, class_name):
        # Коэффициенты в БЕЛОРУССКИХ РУБЛЯХ (BYN)
        # mass: кг за 1 шт, vol: литры (занимаемое место в баке), price: BYN за 1 кг
        data = {
            "PET": {"mass": 0.040, "vol": 1.5, "price": 0.55},  # ПЭТ-бутылка
            "Aluminium": {"mass": 0.015, "vol": 0.5, "price": 2.10},  # Алюминиевая банка
            "PP": {"mass": 0.030, "vol": 0.8, "price": 0.45},  # Полипропилен (ведерки, контейнеры)
            "Paper": {"mass": 0.100, "vol": 0.3, "price": 0.20},  # Обычная бумага/офисная
            "Cardboard": {"mass": 0.400, "vol": 2.5, "price": 0.25},  # Картон (гофротара, объемный)
            "LDPE": {"mass": 0.050, "vol": 0.4, "price": 0.60},  # Пленка, мягкие пакеты (ПВД)
            "HDPE": {"mass": 0.060, "vol": 0.7, "price": 0.75}  # Канистры, флаконы от химии (ПНД)
        }
        if class_name in data:
            d = data[class_name]

            # Распределяем по бакам
            if class_name in ["PET", "PP", "LDPE", "HDPE"]:
                self.stats["current_vol1"] += d["vol"]
            if class_name in ["Paper", "Cardboard"]:
                self.stats["current_vol2"] += d["vol"]

            self.stats["total_mass"] += d["mass"]
            self.stats["total_profit"] += d["mass"] * d["price"]

        self.refresh_stats_ui()


    def refresh_stats_ui(self):
        # Процент заполнения
        fill1 = (self.stats["current_vol1"] / self.tank1_max_vol.get()) * 100
        fill2 = (self.stats["current_vol2"] / self.tank2_max_vol.get()) * 100

        text = (
            f"Бак 1 (Пластик): {fill1:.1f}% ({self.stats['current_vol1']:.1f}/{self.tank1_max_vol.get()} л)\n"
            f"Бак 2 (Металл):  {fill2:.1f}% ({self.stats['current_vol2']:.1f}/{self.tank2_max_vol.get()} л)\n"
            f"Общая масса: {self.stats['total_mass']:.2f} кг | "
            f"Прибыль: {self.stats['total_profit']:.2f} руб."
        )
        self.stats_label.configure(text=text)

        # Уведомление при переполнении
        current_time = time.time()
        if (fill1 > 90 or fill2 > 90) and (current_time - self.last_alert_time > 30):
            self.stats_label.configure(text_color="red")
            self.speak_cool("Внимание! Бак заполнен. Требуется техническое обслуживание.")
            self.last_alert_time = current_time
        elif fill1 > 90 or fill2 > 90:
            self.stats_label.configure(text_color="red")
        else:
            self.stats_label.configure(text_color="white")


    def draw_dashboard(self, img):
        # Рисуем полупрозрачную подложку (черный прямоугольник)
        overlay = img.copy()
        cv2.rectangle(overlay, (10, 10), (280, 220), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

        # Заголовок системы
        cv2.putText(img, "ECO-SORT AI MONITOR", (20, 35),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (255, 200, 0), 1)
        cv2.line(img, (20, 45), (260, 45), (255, 200, 0), 1)

        y_offset = 80
        # Добавляем все твои 8 категорий (белорусский стандарт)
        stats = [
            (f"PET/HDPE: {self.counts['PET'] + self.counts['HDPE']}", (0, 255, 0)),
            (f"METALS: {self.counts['Aluminium']}", (0, 255, 255)),
            (f"GLASS: {self.counts['Glass']}", (255, 100, 100)),
            (f"SYSTEM: {'JAM DETECTED' if self.any_jam else 'OPERATIONAL'}",
             (0, 0, 255) if self.any_jam else (0, 255, 0))
        ]

        for text, color in stats:
            cv2.putText(img, text, (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y_offset += 35


    def execute_shot(self, obj_id):
        ts = time.strftime('%H:%M:%S')
        msg = f">>> [{ts}] ID:{obj_id} - ПШИК! (Клапан открыт)\n"

        # Вывод в твой текстовый блок в интерфейсе
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg, "fire_tag")
        self.log_box.tag_config("fire_tag", foreground="lime")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")
        self.speak_cool("Beep!")

        print(f"DEBUG: Подан сигнал на порт для объекта {obj_id}")


    # 2. Метод обновления параметров из полей ввода (ширина/скорость)
    def update_params(self, event=None):
        try:
            # Считываем ширину
            w_val = self.width_entry.get().replace(',', '.')
            if w_val:
                self.width_val = float(w_val)

            # Считываем скорость
            s_val = self.speed_entry.get().replace(',', '.')
            if s_val:
                self.speed_val = float(s_val)

            print(f"Параметры обновлены: Ширина={self.width_val}см, Скорость={self.speed_val}м/с")
        except ValueError:
            # Игнорируем, если пользователь ввел букву вместо цифры
            pass


    # 3. математика цвета (которую мы обсуждали)
    def closest_color(self, average_color, colors):
        average_color_np = np.array(average_color)
        min_distance = float('inf')
        closes_color = (90, 114, 171)

        for color in colors:
            color_np = np.array(color)
            distance = np.linalg.norm(color_np - average_color_np)
            if distance < min_distance:
                min_distance = distance
                closes_color = color
        return closes_color


    def classify_by_ocr(self, text_list, db):
        text_blob = " ".join(text_list).lower()

        # Ищем бренд в тексте и получаем название категории
        found_category = None
        for category, brands in db.items():
            for brand in brands:
                if brand.lower() in text_blob:
                    found_category = category
                    break
            if found_category: break

        # 2. Конвертируем название в ID
        if found_category and found_category in self.category_to_id:
            return self.category_to_id[found_category]

        return None

    def update_image_on_ui(self, img):
        if img is None: return

        # 1. Конвертация
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        # 2. Создаем объект (фиксированный размер для стабильности)
        # Используй те самые 1520x980
        self.img_tk = ctk.CTkImage(light_image=img_pil, size=(1520, 980))

        # 3. Применяем и ОБНУЛЯЕМ текст (чтобы убрать "Ожидание камеры")
        self.video_label.configure(image=self.img_tk, text="")
        self.video_label.image = self.img_tk

        # КРИТИЧЕСКИ ВАЖНО: Даем GUI время "дохнуть"
        self.update()


    def update_slider_label(self, value):
        # Эта функция обновляет текст над ползунком при его движении
        self.slider_label.configure(text=f"УВЕРЕННОСТЬ: {int(value)}%")


    def update_slider_label2(self, value):
        # Эта функция обновляет текст над ползунком при его движении
        self.slider_label2.configure(text=f"ПРОВЕРЯТЬ БРЕНД ОТ: {int(value)}%")

    def run_ocr_async(self, roi, obj_id):
        """Метод для запуска в отдельном потоке"""
        try:
            # Тяжелая операция выполняется здесь
            ocr_results = self.reader.readtext(roi)
            found_texts = [res[1] for res in ocr_results]

            # Сверяем с базой
            confirmed_category = self.classify_by_ocr(found_texts, self.brand_db)

            if confirmed_category:
                # Находим ID категории по названию
                new_cls_id = confirmed_category
                if new_cls_id is not None:
                    # Обновляем класс объекта прямо в истории
                    self.history[obj_id]["forced_cls"] = new_cls_id
                    print(f"OCR в фоне подтвердил: {confirmed_category} для ID {obj_id}")
        except Exception as e:
            print(f"Ошибка в фоновом OCR: {e}")


    def video_worker(self):
        # Ждем 1 секунду, чтобы GUI точно отрисовался и переменные создались
        time.sleep(1)

        try:
            model_choice = self.model_var.get()  # Используем то имя, которое дали в OptionMenu
            if "v6" in model_choice:
                current_coco = self.coco_path
            else:
                current_coco = self.coco7_path
        except AttributeError:
            # Если вдруг поток все равно обогнал GUI, берем дефолт
            current_coco = self.coco7_path

        with open(current_coco, "r") as f:
            class_list = f.read().split("\n")

        # Генерация цветов (каждый раз новая)
        detection_colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in
                            class_list]

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ОШИБКА: Не удалось открыть камеру! Проверь подключение или индекс (0/1).")

        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()

        # 2. Узнаем ширину сайдбара
        sidebar_w = self.sidebar.winfo_width()
        if sidebar_w <= 1:  # Если окно еще не отрисовалось, берем значение по умолчанию
            sidebar_w = 300

            # 3. Устанавливаем разрешение камеры под ОСТАВШЕЕСЯ место
        video_w = screen_w - sidebar_w

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, video_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, screen_h)

        line_x = int(video_w * 0.80)

        while self.running:
            ret, img = cap.read()
            if not ret: break

            self.frame_count += 1
            '''if self.frame_count % 3 != 0:
                self.update_image_on_ui(img)
                continue'''

            '''ai_size = 640
            frame_ai = cv2.resize(img, (ai_size, ai_size), interpolation=cv2.INTER_NEAREST)'''
            #print("interpolation=cv2.INTER_NEAREST")
            # --- 2. ПОДГОТОВКА ДЛЯ ВЫВОДА (1520x980) ---
            # Берем ОРИГИНАЛЬНЫЙ кадр и тянем его под интерфейс
            '''view_w, view_h = 1520, 980
            frame_ui = img'''

            # --- 3. ПЕРЕСЧЕТ КООРДИНАТ ДЛЯ ЛИНИИ И БОКСОВ ---
            # Коэффициент: во сколько раз окно вывода больше окна ИИ
            '''scale_x = view_w / ai_size
            scale_y = view_h / ai_size'''

            height_img, width_img = img.shape[:2]
            center_img_x, center_img_y = width_img / 2, height_img / 2

            # ИНФЕРЕНС с порогом из слайдера.
            # Используем persist=True для работы трекера (ID объектов)
            results = self.model.track(img, persist=True, conf=self.slider_var.get() / 100, verbose=False)
            if results[0].boxes.id is not None:
                ids = results[0].boxes.id.int().cpu().tolist()
                boxes_data = results[0].boxes
                for i, box in enumerate(boxes_data):
                    cls_id = int(box.cls.numpy()[0])
                    conf = box.conf.numpy()[0]
                    bb = box.xyxy.numpy()[0]
                    obj_id = int(box.id.numpy()[0])

                    x1, y1, x2, y2 = map(int, bb)
                    '''x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
                    y1, y2 = int(y1 * scale_y), int(y2 * scale_y)'''
                    if self.frame_count % 30 == 0:
                        ids_now = [int(i) for i in ids if i is not None]
                        to_delete = []

                        for h_id in list(self.history.keys()):
                            if h_id not in ids_now:
                                last_seen = self.history[h_id].get("last_seen", 0)
                                if self.frame_count - last_seen > 60:  # 60 кадров ожидания
                                    to_delete.append(h_id)

                        for h_id in to_delete:
                            del self.history[h_id]

                    # --- ВОТ ЗДЕСЬ НАЧИНАЕТСЯ РАБОТА С HIST ---
                    # 1. Если этого ID еще нет в истории — создаем запись
                    if obj_id not in self.history:
                        self.history[obj_id] = {
                            "last_pos": (x1, y1),
                            "stop_frames": 0,
                            "confirmed": False,
                            "counted": False,
                            "frames": [],
                        }
                    # 2. Берем ссылку на историю конкретно этого объекта
                    hist = self.history[obj_id]
                    # 3. Твой код расчета затора (из прошлого сообщения)
                    old_pos = hist["last_pos"]
                    distance = ((x1 - old_pos[0]) ** 2 + (y1 - old_pos[1]) ** 2) ** 0.5

                    if distance < 5:
                        hist["stop_frames"] += 1
                    else:
                        hist["stop_frames"] = 0
                        hist["last_pos"] = (x1, y1)

                    # 4. Реакция на СТОП
                    if hist["stop_frames"] == 90:
                        self.any_jam = True
                        #self.voice.speak("Please! Jam on the line. Stop it!")
                        self.speak_cool("Please! Jam on the line. Stop it!")
                    cx = (x1 + x2) // 2
                    # Проверяем подтверждение (3 кадра)
                    is_confirmed = self.history.get(obj_id, {}).get("confirmed", False)
                    if is_confirmed:
                        # Если объект пересек линию слева направо
                        if cx > line_x:
                            if not (self.model_inner_type == 2 and cls_id == 8):
                                # Стреляем только 1 раз.
                                if not self.history[obj_id].get("fired", False):
                                    self.execute_shot(obj_id)
                                    # ВЫЗЫВАЕМ ЭКОНОМИКУ ТОЛЬКО ТУТ! (добавить визуальную оценку) #WORK HERE
                                    self.update_economics(self.id_to_category[cls_id])
                                    self.history[obj_id]["fired"] = True

                    show = True  # Флаг отображения
                    # --- ЛОГИКА ЗАПРЕТНЫХ КЛАССОВ ---
                    # Например, если модель v7 и это "мусорный" класс
                    if self.model_inner_type == 2 and cls_id == 8:
                        show = False

                    # ONLY FROM HERE
                    # ONLY FROM HERE
                    # ONLY FROM HERE
                    if (
                            (self.slider_var2.get() * 1.00) / 100 < conf < (self.slider_var.get() * 1.00) / 100 and not self.history[obj_id].get("ocr_started", False)):
                        roi = img[y1:y2, x1:x2]
                        if roi.size > 0:
                            # Помечаем, что мы уже начали OCR для этого объекта, чтобы не плодить 1000 потоков
                            self.history[obj_id]["ocr_started"] = True

                            # Запускаем поток
                            thread = threading.Thread(
                                target=self.run_ocr_async,
                                args=(roi.copy(), obj_id),  # Передаем копию ROI
                                daemon=True
                            )
                            thread.start()
                    # --- ПРИМЕНЕНИЕ РЕЗУЛЬТАТА ---
                    # Если фоновый поток уже нашел правильный класс, используем его
                    if "forced_cls" in self.history[obj_id]:
                        cls_id = self.history[obj_id]["forced_cls"]
                    # --- АЛГОРИТМ СРЕДНЕГО ПИКСЕЛЯ (для пластика cls_id 0) ---
                    if cls_id == 0 and show:
                        object_area = img[y1:y2, x1:x2]
                        if object_area.size > 0:
                            bg_color = np.array([128, 128, 128])  # Фон
                            mask = np.all(np.abs(object_area - bg_color) > 30, axis=-1)
                            avg_color = cv2.mean(object_area, mask=mask.astype(np.uint8))[:3]

                            # эталонные цвета
                            target_colors = [(61, 166, 26), (212, 0, 5), (67, 54, 44), (147, 155, 159), (90, 114, 171)]
                            final_color = self.closest_color(avg_color, target_colors)

                            # условия запретов по цветам
                            if (final_color == (61, 166, 26) and self.green_neg.get()) or \
                                    (final_color == (212, 0, 5) and self.red_neg.get()) or \
                                    (final_color == (67, 54, 44) and self.brown_neg.get()) or \
                                    (self.alls_neg.get()):
                                show = False
                    # --- ЛОГИКА СТАБИЛЬНОСТИ (3 кадра подряд) ---
                    if show:
                        if obj_id not in self.history:
                            self.history[obj_id] = {"frames": deque(maxlen=3), "confirmed": False}

                        self.history[obj_id]["frames"].append(cls_id)

                        # Если 3 кадра один и тот же класс - ПОДТВЕРЖДАЕМ
                        hist = list(self.history[obj_id]["frames"])
                        if len(hist) == 3 and len(set(hist)) == 1:
                            if not self.history[obj_id]["confirmed"]:
                                self.confirm_object(obj_id, class_list[cls_id], bb)  # Запись в JSON
                                self.history[obj_id]["confirmed"] = True

                    # --- ОТРИСОВКА (Рамки и Текст) ---
                    if show:
                        cv2.rectangle(img, (x1, y1), (x2, y2), detection_colors[cls_id], 3)

                        # расчет сантиметров
                        dist_x = round((center_img_x - (x1 + (x2 - x1) / 2)) * self.width_val / width_img)
                        dist_y = round((center_img_y - (y1 + (y2 - y1) / 2)) * self.width_val / height_img)

                        cv2.putText(img, f"{dist_x}cm x; {dist_y}cm y", (x1, y2 + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                        # группировка (Пластик/Бумага/Остальное)
                        label_text = class_list[cls_id]
                        if 0 <= cls_id <= 3 and self.group_plastic:
                            label_text = "Plastic"
                        elif 4 <= cls_id <= 5 and self.group_paper:
                            label_text = "Paper"

                        cv2.putText(img, f"ID: {obj_id} TYPE: " f"{label_text} {conf * 100:.1f}%", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2)
                    if show:
                        if not self.history[obj_id]["counted"]:
                            category = self.id_to_category[cls_id]
                            self.counts[category] += 1  # Плюсуем только ОДИН раз
                            self.history[obj_id]["counted"] = True  # Ставим метку "УЧТЕНО"
            # Вывод готового кадра
            # --- ЛИНИЯ ОТСТРЕЛА ---
            line_x = int(width_img * 0.85)  # Линия в правой части кадра
            cv2.line(img, (line_x, 0), (line_x, height_img), (0, 0, 255), 2)
            cv2.putText(img, "TRIGGER LINE", (line_x - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            self.draw_dashboard(img)
            # Да да да.
            self.update_image_on_ui(img)

    def confirm_object(self, obj_id, label, box):
        # 0. Сначала формируем строку лога
        log_msg = f"> {time.strftime('%H:%M:%S')} ID:{obj_id} [{label}]\n"

        # 1. Пишем в файл (полная история)
        try:
            with open("full_history_log.txt", "a", encoding="utf-8") as f:
                f.write(log_msg)
        except Exception as e:
            print(f"Ошибка записи в файл: {e}")

        self.counter += 1
        self.count_label.configure(text=f"ОБЪЕКТОВ: {self.counter}")

        log_msg = f"> {time.strftime('%H:%M:%S')} ID:{obj_id} [{label}]\n"

        # 1. Разблокируем для редактирования
        self.log_box.configure(state="normal")

        # 2. Проверка лимита строк (например, храним последние 50 записей)
        # Получаем количество строк через метод index
        line_count = float(self.log_box.index('end-1c').split('.')[0])
        if line_count > 50:
            # Удаляем первую строку (от начала 1.0 до конца первой строки 2.0)
            self.log_box.delete("1.0", "2.0")

        # 3. Вставляем новую запись
        self.log_box.insert("end", log_msg)
        self.log_box.see("end")

        # 4. Снова блокируем от ручного ввода
        self.log_box.configure(state="disabled")

        # Бесшумная запись в JSON для робота
        data = {"obj_id": int(obj_id), "class": label, "x": float((box[0] + box[2]) / 2)}
        with open("robot_command.json", "w") as f:
            json.dump(data, f)

    def stop_app(self):
        self.running = False
        self.destroy()


if __name__ == "__main__":
    app = EcoSortApp()
    app.mainloop()