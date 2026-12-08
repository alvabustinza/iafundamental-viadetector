"""Traza una vía por foto. Guarda etiquetas para YOLO o carga un best.pt propio."""

import argparse
import hashlib
from pathlib import Path
from queue import Empty, Queue
from tempfile import NamedTemporaryFile
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageOps, ImageTk


DATA_DIR = Path(__file__).resolve().parent / "data"
PENDING_PHOTOS = DATA_DIR / "original" / "imagenes"
WORKED_PHOTOS = DATA_DIR / "original" / "trabajadas"
LABELS = {"seca": "Seca", "mojada": "Mojada"}
SPLITS = {"Entrenamiento": "train", "Validación": "val", "Prueba": "test"}
RESAMPLE = Image.Resampling.LANCZOS


def prepare_road(image, polygon):
    """Conserva toda la vía trazada en una imagen cuadrada sin deformarla."""
    if len(set(polygon)) < 3:
        raise ValueError("Marca al menos tres puntos distintos sobre el contorno.")
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    x0, y0, x1, y1 = mask.getbbox()
    if x1 - x0 < 12 or y1 - y0 < 12:
        raise ValueError("Marca un área más grande de la vía.")
    foreground = image.crop((x0, y0, x1, y1))
    region_mask = mask.crop((x0, y0, x1, y1))
    background = Image.new("RGB", foreground.size, (128, 128, 128))
    background.paste(foreground, mask=region_mask)
    return ImageOps.pad(background, (512, 512), method=RESAMPLE, color=(128, 128, 128))


def find_example(dataset, photo_id):
    name = f"via_{photo_id}.jpg"
    for folder in SPLITS.values():
        for category in LABELS:
            existing = dataset / folder / category / name
            if existing.is_file():
                return existing
    return None


def save_example(dataset, photo_id, split, label, image):
    existing = find_example(dataset, photo_id)
    if existing is not None:
        return existing, False

    destination = dataset / split / label / f"via_{photo_id}.jpg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            image.save(temporary, format="JPEG", quality=95)
            temporary.close()
            temporary_path.replace(destination)
        finally:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
    return destination, True


def archive_photo(source, photo_id):
    relative = source.relative_to(PENDING_PHOTOS.resolve())
    destination = WORKED_PHOTOS / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as photo:
        if hashlib.file_digest(photo, "sha256").hexdigest()[:24] != photo_id:
            raise OSError("La foto original cambió desde que se abrió.")
    candidate = destination
    counter = 1
    while candidate.exists():
        candidate = destination.with_name(f"{destination.stem}_{counter}{destination.suffix}")
        counter += 1
    return source.rename(candidate)


class RoadLabeler:
    def __init__(self, root, dataset, weights=None):
        self.root = root
        self.dataset = dataset
        self.weights = weights
        self.model = None
        self.loaded_weights = None
        self.original = None
        self.photo_path = None
        self.photo_id = None
        self.vertices = []
        self.closed = False
        self.rendered_image = None
        self.view = None
        self.predictions = Queue()
        self.running = False

        root.title("Clasificación de vías mineras")
        root.geometry("1100x800")
        root.minsize(790, 500)

        actions = ttk.Frame(root, padding=(10, 8))
        actions.pack(fill="x")
        for caption, command in (
            ("Abrir foto", self.open_photo),
            ("Deshacer punto", self.undo),
            ("Borrar trazado", self.reset),
            ("Cerrar contorno", self.close_polygon),
            ("Ver recorte", self.preview),
        ):
            ttk.Button(actions, text=caption, command=command).pack(side="left", padx=(0, 6))

        ttk.Label(
            root,
            text="Haz clic en los bordes de la vía. Cierra el contorno para guardar o clasificar.",
            padding=(10, 0, 10, 6),
        ).pack(anchor="w")

        self.canvas = tk.Canvas(root, background="#202327", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.add_point)
        root.bind("<Return>", lambda event: self.close_polygon())

        controls = ttk.Frame(root, padding=(10, 8))
        controls.pack(fill="x")
        self.split = tk.StringVar(value="Entrenamiento")
        ttk.Combobox(controls, textvariable=self.split, values=list(SPLITS),
                     state="readonly", width=16).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Guardar seca", command=lambda: self.save("seca")).pack(side="left")
        ttk.Button(controls, text="Guardar mojada",
                   command=lambda: self.save("mojada")).pack(side="left", padx=6)
        self.predict_button = ttk.Button(controls, text="Clasificar con YOLO", command=self.predict)
        self.predict_button.pack(side="right")

        ttk.Label(
            root,
            text="Marca Mojada cuando la vía muestre franjas alternadas de riego.",
            padding=(10, 0, 10, 4),
        ).pack(anchor="w")
        self.status = tk.StringVar(value="Abre una foto para comenzar.")
        ttk.Label(root, textvariable=self.status, padding=(10, 0, 10, 8),
                  wraplength=750).pack(anchor="w")

    def open_photo(self, filename=None):
        filename = filename or filedialog.askopenfilename(
            parent=self.root,
            initialdir=PENDING_PHOTOS,
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp *.bmp"), ("Todos", "*.*")],
        )
        if not filename:
            return
        try:
            path = Path(filename).resolve()
            with path.open("rb") as photo:
                photo_id = hashlib.file_digest(photo, "sha256").hexdigest()[:24]
                photo.seek(0)
                with Image.open(photo) as image:
                    original = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError) as error:
            messagebox.showerror("No se pudo abrir la foto", str(error), parent=self.root)
            return
        existing = find_example(self.dataset, photo_id)
        if existing is not None and path.is_relative_to(PENDING_PHOTOS.resolve()):
            self.original = None
            self.photo_id = None
            self.photo_path = None
            self.reset()
            self.finish_label(path, photo_id, existing, saved=False)
            return
        self.original = original
        self.photo_path = path
        self.photo_id = photo_id
        self.reset()
        self.status.set(f"{path.name} · Marca el contorno de una vía.")

    def draw(self, _event=None):
        canvas = self.canvas
        canvas.delete("all")
        if self.original is None:
            return
        width, height = self.original.size
        available_w = max(canvas.winfo_width() - 12, 1)
        available_h = max(canvas.winfo_height() - 12, 1)
        scale = min(available_w / width, available_h / height)
        display_w, display_h = max(1, round(width * scale)), max(1, round(height * scale))
        x0 = (canvas.winfo_width() - display_w) / 2
        y0 = (canvas.winfo_height() - display_h) / 2
        sx, sy = display_w / width, display_h / height
        self.view = (x0, y0, display_w, display_h, sx, sy)
        self.rendered_image = ImageTk.PhotoImage(self.original.resize((display_w, display_h), RESAMPLE))
        canvas.create_image(x0, y0, anchor="nw", image=self.rendered_image)
        self.draw_polygon()

    def draw_polygon(self):
        self.canvas.delete("trazo")
        if not self.vertices or self.view is None:
            return
        x0, y0, _, _, sx, sy = self.view
        display_points = [(x0 + x * sx, y0 + y * sy) for x, y in self.vertices]
        if self.closed:
            display_points.append(display_points[0])
        if len(display_points) >= 2:
            coordinates = [coordinate for point in display_points for coordinate in point]
            self.canvas.create_line(*coordinates, fill="#00e7bb", width=3, tags="trazo")
        for x, y in display_points:
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#00e7bb",
                                    outline="#171717", tags="trazo")

    def add_point(self, event):
        if self.view is None or self.closed:
            return
        x0, y0, w, h, sx, sy = self.view
        if x0 <= event.x < x0 + w and y0 <= event.y < y0 + h:
            self.vertices.append((int((event.x - x0) / sx), int((event.y - y0) / sy)))
            self.draw_polygon()

    def undo(self):
        if self.closed:
            self.closed = False
            self.status.set("Puedes editar el contorno y volver a cerrarlo.")
        elif self.vertices:
            self.vertices.pop()
        self.draw_polygon()

    def reset(self):
        self.vertices.clear()
        self.closed = False
        if self.original is not None:
            self.status.set("Traza el contorno de la vía.")
        self.draw()

    def close_polygon(self):
        if self.original is None:
            self.status.set("Primero abre una foto.")
            return
        if len(set(self.vertices)) < 3:
            self.status.set("Marca al menos tres puntos distintos para cerrar el contorno.")
            return
        self.closed = True
        self.status.set("Contorno cerrado. Puedes ver el recorte, etiquetar o clasificar.")
        self.draw_polygon()

    def road_image(self):
        if not self.closed:
            self.status.set("Dibuja la vía y pulsa Cerrar contorno.")
            return None
        try:
            return prepare_road(self.original, self.vertices)
        except ValueError as error:
            self.status.set(str(error))
            return None

    def preview(self):
        road = self.road_image()
        if road is None:
            return
        window = tk.Toplevel(self.root)
        window.title("Recorte para el clasificador")
        preview = ImageTk.PhotoImage(road.resize((400, 400), RESAMPLE))
        label = ttk.Label(window, image=preview)
        label.image = preview
        label.pack()

    def save(self, label):
        road = self.road_image()
        if road is None:
            return
        try:
            path, saved = save_example(self.dataset, self.photo_id, SPLITS[self.split.get()], label, road)
        except OSError as error:
            messagebox.showerror("No se pudo guardar el recorte", str(error), parent=self.root)
            return
        self.finish_label(self.photo_path, self.photo_id, path, saved)

    def finish_label(self, source, photo_id, crop, saved):
        relative = crop.relative_to(self.dataset)
        action = "Guardado" if saved else "Esta foto ya está guardada"
        status = f"{action} · {relative}"
        if source.is_relative_to(PENDING_PHOTOS.resolve()):
            try:
                archived = archive_photo(source, photo_id)
            except OSError as error:
                self.status.set(f"{status} · Original pendiente de mover")
                messagebox.showwarning(
                    "El recorte está guardado",
                    f"El original sigue en su carpeta. Vuelve a abrirlo para reintentar el traslado.\n\n{error}",
                    parent=self.root,
                )
                return
            if self.photo_path == source:
                self.photo_path = archived
            status += f" · Original en trabajadas: {archived.name}"
        self.status.set(status)

    def predict(self):
        if self.running:
            return
        road = self.road_image()
        if road is None:
            return
        if not self.weights:
            self.weights = filedialog.askopenfilename(
                parent=self.root, title="Selecciona los pesos de tu clasificador",
                filetypes=[("Modelo YOLO", "*.pt")],
            )
        if not self.weights:
            return
        self.running = True
        self.predict_button.state(["disabled"])
        self.status.set("Clasificando la vía trazada…")
        trace = (self.photo_id, tuple(self.vertices))
        Thread(target=self.predict_in_background, args=(road, trace), daemon=True).start()
        self.root.after(100, self.poll_prediction)

    def predict_in_background(self, road, trace):
        try:
            from ultralytics import YOLO

            if self.loaded_weights != self.weights:
                model = YOLO(self.weights)
                names = model.names
                names = names.values() if isinstance(names, dict) else names
                canonical = {"seca": "seca", "seco": "seca", "mojada": "mojada", "mojado": "mojada"}
                classes = [canonical.get(str(name).strip().lower()) for name in names]
                if model.task != "classify" or sorted(c for c in classes if c) != sorted(LABELS) or len(classes) != 2:
                    raise ValueError("Selecciona un modelo YOLO de clasificación entrenado con las dos clases seca y mojada.")
                self.model = model
                self.loaded_weights = self.weights
            result = self.model.predict(source=road, verbose=False)[0]
            label = result.names[result.probs.top1].strip().lower()
            state = "Seca" if label in {"seca", "seco"} else "Mojada"
            confidence = float(result.probs.top1conf)
            self.predictions.put((trace, f"Predicción: {state} · Confianza del modelo: {confidence:.1%}", None))
        except ImportError as error:
            self.predictions.put((trace, None, f"Instala Ultralytics en este Python con: py -m pip install ultralytics\n\n{error}"))
        except Exception as error:
            self.predictions.put((trace, None, str(error)))

    def poll_prediction(self):
        try:
            trace, prediction, error = self.predictions.get_nowait()
        except Empty:
            self.root.after(100, self.poll_prediction)
            return
        self.running = False
        self.predict_button.state(["!disabled"])
        if error:
            self.weights = None
            self.status.set("Puedes seleccionar otro archivo de pesos al volver a clasificar.")
            messagebox.showerror("No se pudo clasificar", error, parent=self.root)
        elif self.closed and trace == (self.photo_id, tuple(self.vertices)):
            self.status.set(prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("foto", nargs="?", help="Foto que se abre al iniciar")
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset_vias",
                        help="Carpeta de salida para los recortes etiquetados")
    parser.add_argument("--modelo", type=Path, help="Pesos .pt de un clasificador YOLO entrenado")
    args = parser.parse_args()
    root = tk.Tk()
    app = RoadLabeler(root, args.dataset, str(args.modelo) if args.modelo else None)
    if args.foto:
        root.after_idle(lambda: app.open_photo(args.foto))
    root.mainloop()


if __name__ == "__main__":
    main()
