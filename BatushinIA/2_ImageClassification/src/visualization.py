import cv2
from matplotlib.figure import Figure


def plot_histogram(histogram, output=None, ax=None):
    """Рисует гистограмму отдельно или на переданных осях."""
    if ax is None:
        ax = Figure(figsize=(8, 4), layout="constrained").subplots()
    ax.bar(range(len(histogram)), histogram, width=1)
    ax.set(xlabel="Номер визуального слова", ylabel="Доля дескрипторов",
           title="Мешок визуальных слов")
    if output is not None:
        ax.figure.savefig(output)
    return ax


def visualize_image_with_histogram(image, histogram, label, output):
    figure = Figure(figsize=(12, 5), layout="constrained")
    photo, chart = figure.subplots(1, 2)
    photo.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    photo.set_title(label)
    photo.axis("off")
    plot_histogram(histogram, ax=chart)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
