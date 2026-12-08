<div align="center">

# 🧠 Непрерывное обучение на MNIST

**Как сильно сеть забывает старые задачи и что с этим делает EWC?**

Курсовая работа по нейронным сетям · Андреев И. А., ВИШ РУТ (МИИТ)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.3.5-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![MNIST](https://img.shields.io/badge/Данные-MNIST-4C8CBF)

[Открыть ноутбук](<Курсовая работа.ipynb>) · [Результаты по прогонам](results/results.json) · [Скачать веса EWC](results/ewc_checkpoint.npz)

![Точность на пяти парах MNIST после каждого этапа обучения](results/accuracy.png)

</div>

## 🚀 О проекте

Сеть начинает с пары `0/1`, затем учит `2/3`, `4/5`, `6/7` и `8/9`. После каждой пары снова проверяем её на всех уже пройденных задачах. Так видно, сколько качества она потеряла, пока училась на новых цифрах.

Сравниваем обычное дообучение и **Elastic Weight Consolidation (EWC)**. EWC штрафует изменение весов, важных для старых задач. В основной серии 10 парных прогонов с одинаковыми начальными весами и порядком мини-пакетов для двух методов. В дополнительных сериях меняем порядок задач или состав пар.

## 📊 Результаты

| Показатель | Обычное дообучение | EWC |
|---|---:|---:|
| Среднее забывание, п. п. ↓ | 32,8 | **11,3** |
| Средняя итоговая точность, % ↑ | 70,2 | **82,0** |
| Точность на последней паре `8/9`, % ↑ | **92,4** | 76,6 |

С EWC забывание оказалось ниже во всех десяти парных прогонах (`p = 0,00195`, двусторонний критерий знаков). Старые задачи сохранились лучше, но точность на последней паре снизилась. Эксперимент устроен так, что пара цифр известна при проверке. Точность считается внутри этой пары.

## ⚡ Быстрый старт

Понадобится **Python 3.12**. Открой терминал в корне проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe plot_results.py
```

В Linux и macOS вместо `.\.venv\Scripts\python.exe` используй `.venv/bin/python`. Всё считается на CPU. При первом запуске MNIST скачивается в `data/mnist.npz` (около 11 МБ). Для локальной копии передай `--data "путь/к/mnist.npz"` при запуске `experiment.py`.

### 📓 Jupyter

В [ноутбуке](<Курсовая работа.ipynb>) уже сохранены выводы ячеек. Чтобы пересчитать результаты, запусти JupyterLab из корня проекта и выбери **Run All Cells**:

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab
```

### 💾 Сохранённая модель

Функция `load_checkpoint` из `checkpoint.py` загружает веса из `results/ewc_checkpoint.npz`. Веса выбраны по валидационной точности. У этой модели **81,6%** средней точности на тесте. Значение **82,0%** в таблице — среднее основной серии.

Чтобы заново выбрать модель, проверить её после загрузки и замерить время обеих схем, запусти:

```powershell
.\.venv\Scripts\python.exe checkpoint.py
```

## 🗂 Структура репозитория

```text
.
├── Курсовая работа.ipynb     # эксперимент и пояснения
├── experiment.py            # данные, обучение, EWC и метрики
├── plot_results.py          # график точности по этапам
├── checkpoint.py            # сохранение и загрузка весов, замеры ресурсов
├── requirements.txt         # зависимости
├── README.md
└── results/
    ├── accuracy.csv         # точность по парам, этапам и прогонам
    ├── accuracy.png         # график точности
    ├── results.json         # метрики и результат критерия знаков
    ├── resources.json       # время, память и точность сохранённой модели
    └── ewc_checkpoint.npz   # веса модели EWC
```

## 📚 Источники

- [Overcoming catastrophic forgetting in neural networks — статья об EWC](https://arxiv.org/abs/1612.00796)
- [MNIST — описание и данные](https://github.com/cvdfoundation/mnist)
