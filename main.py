import librosa as lb  # Импортирование библиотек
import matplotlib.pyplot as plt
import numpy as np
from tkinter import *
import soundfile as sf
from easygui import fileopenbox, filesavebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class App(Tk):
    """Приложение"""
    def __init__(self):
        """TKinter GUI"""
        super().__init__()
        # Инициализация переменных класса
        self.s = None
        self.plot = None
        self.parameters = None
        self.y_percussive = None
        self.y_harmonic = None
        self.percussive_2 = None
        self.harmonic_2 = None
        self.chroma = None
        self.percussive = None
        self.harmonic = None
        self.img = None
        self.ax = None
        self.fig = None
        self.stft = None
        self.sr = None
        self.data = None
        self.file = None

        # Графический интерфейс
        self.geometry("960x670")
        self.button_1 = Button(self, text="Выбрать файл")
        self.button_1.config(command=self.get_file)
        self.button_1.place(x=132, y=0)
        self.button_2 = Button(self, text="Вывести графики")
        self.button_2.config(command=self.get_plot)
        self.button_2.place(x=123, y=28)
        self.button_3 = Button(self, text="Сохранить трек")
        self.button_3.config(command=self.save_files)
        self.button_3.place(x=128, y=56)
        self.text = Text(width=30, height=5, wrap=WORD)
        self.text.place(x=350, y=0)

    def get_file(self):
        """Получение файла, получение информации о файле"""
        self.file = fileopenbox()
        self.data, self.sr = lb.load(self.file)
        self.stft = lb.stft(self.data)
        self.parameters = (f"Время: {lb.get_duration(y=self.data, sr=self.sr)} "
                           f"Частота дискретизации: {lb.get_samplerate(self.file)}")
        self.text.insert(INSERT, self.parameters)

    def get_plot(self):
        """Вывод спектрограмм и хроматограмм"""
        # Спектрограмма
        self.fig, self.ax = plt.subplots(nrows=4, ncols=1, sharex=True, figsize=(10, 5))
        self.img = lb.display.specshow(lb.amplitude_to_db(np.abs(self.stft), ref=np.max(np.abs(self.stft))),
                                       y_axis='log', x_axis='time', ax=self.ax[0])
        self.ax[0].set(title='Спектрограмма')
        self.ax[0].label_outer()
        # Разделение и вывод спектрограмм гармонических и ударных компонентов
        self.harmonic, self.percussive = lb.decompose.hpss(self.stft, margin=2)
        lb.display.specshow(lb.amplitude_to_db(np.abs(self.harmonic), ref=np.max(np.abs(self.stft))), y_axis='log',
                            x_axis='time', ax=self.ax[1])
        self.ax[1].set(title='Гармонические компоненты')
        self.ax[1].label_outer()
        lb.display.specshow(lb.amplitude_to_db(np.abs(self.percussive), ref=np.max(np.abs(self.stft))), y_axis='log',
                            x_axis='time', ax=self.ax[2])
        self.ax[2].set(title='Ударные компоненты')
        self.ax[2].label_outer()
        # Хроматограмма
        self.s = np.abs(self.harmonic)
        self.chroma = lb.feature.chroma_stft(S=self.s, sr=self.sr)
        lb.display.specshow(self.chroma, y_axis='chroma', x_axis='time', ax=self.ax[3])
        self.ax[3].set(title='Разложение на ноты')
        self.ax[3].label_outer()
        self.fig.colorbar(self.img, ax=self.ax)
        # Вывод виджета
        self.plot = FigureCanvasTkAgg(self.fig)
        self.plot.get_tk_widget().place(x=0, y=110)

    def save_files(self):
        """Сохранение файлов с гармоническими и ударными компонентами"""
        self.harmonic_2, self.percussive_2 = lb.decompose.hpss(self.stft, margin=1)

        self.y_harmonic = lb.istft(self.harmonic_2, length=len(self.data))
        filesavebox(sf.write('harmonic_file.mp3', self.y_harmonic, int(self.sr)), filetypes=["*.mp3"],
                    default="harmonic_file.mp3")
        self.y_percussive = lb.istft(self.percussive_2, length=len(self.data))
        filesavebox(sf.write("percussive_file.mp3", self.y_percussive, int(self.sr)), filetypes=["*.mp3"],
                    default="percussive_file.mp3")


if __name__ == "__main__":  # Запуск приложения
    run = App()
    run.mainloop()
