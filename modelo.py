from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


FEATURES = ["area", "habitaciones", "edad", "distancia"]
TARGET = "precio"
CSV_HEADERS = [*FEATURES, TARGET]
USA_HOUSING_REQUIRED_HEADERS = ["price", "bedrooms", "bathrooms", "sqft_living", "yr_built", "date"]
DEFAULT_DATASET_PATH = Path(__file__).with_name("USA Housing Dataset.csv")


@dataclass
class TrainedModel:
	coefficients: list[float]
	estimator: LinearRegression
	r2: float
	rmse: float
	rows: int


def parse_float(value: str, field_name: str) -> float:
	cleaned = value.strip().replace(",", ".")
	if not cleaned:
		raise ValueError(f"El campo '{field_name}' esta vacio.")
	try:
		return float(cleaned)
	except ValueError as error:
		raise ValueError(f"El campo '{field_name}' debe ser numerico.") from error


def parse_sale_year(value: str) -> int:
	cleaned = value.strip()
	if not cleaned:
		return datetime.now().year
	try:
		return int(cleaned[:4])
	except ValueError as error:
		raise ValueError("El campo 'date' debe iniciar con un año valido (ejemplo: 2014-05-09).") from error


def map_usa_housing_row(row: dict[str, str], line_number: int) -> dict[str, float]:
	sale_year = parse_sale_year(row.get("date", ""))
	built_year = parse_float(row.get("yr_built", ""), f"yr_built (linea {line_number})")
	house_age = max(0.0, float(sale_year) - built_year)
	return {
		"area": parse_float(row.get("sqft_living", ""), f"sqft_living (linea {line_number})"),
		"habitaciones": parse_float(row.get("bedrooms", ""), f"bedrooms (linea {line_number})"),
		"edad": house_age,
		"distancia": parse_float(row.get("bathrooms", ""), f"bathrooms (linea {line_number})"),
		"precio": parse_float(row.get("price", ""), f"price (linea {line_number})"),
	}


def load_csv_dataset(path: str | Path) -> list[dict[str, float]]:
	source = Path(path)
	with source.open("r", newline="", encoding="utf-8-sig") as file:
		reader = csv.DictReader(file)
		if reader.fieldnames is None:
			raise ValueError("El archivo CSV no tiene encabezados.")
		if all(column in reader.fieldnames for column in CSV_HEADERS):
			schema = "default"
		elif all(column in reader.fieldnames for column in USA_HOUSING_REQUIRED_HEADERS):
			schema = "usa_housing"
		else:
			expected = ", ".join(CSV_HEADERS)
			expected_alt = ", ".join(USA_HOUSING_REQUIRED_HEADERS)
			raise ValueError(
				"El CSV no coincide con un formato soportado. "
				f"Formato A: {expected}. Formato B: {expected_alt}."
			)

		rows: list[dict[str, float]] = []
		for line_number, row in enumerate(reader, start=2):
			if schema == "default":
				parsed = {}
				for column in CSV_HEADERS:
					try:
						parsed[column] = parse_float(row.get(column, ""), f"{column} (linea {line_number})")
					except ValueError as error:
						raise ValueError(str(error)) from error
			else:
				try:
					parsed = map_usa_housing_row(row, line_number)
				except ValueError as error:
					raise ValueError(str(error)) from error
			rows.append(parsed)

	if len(rows) < len(FEATURES) + 2:
		raise ValueError("Se necesitan al menos 6 filas para entrenar el modelo.")
	return rows


def fit_linear_regression(dataset: Iterable[dict[str, float]]) -> TrainedModel:
	rows = list(dataset)
	if not rows:
		raise ValueError("No hay datos para entrenar el modelo.")

	x_values = np.array([[row[feature] for feature in FEATURES] for row in rows], dtype=float)
	y_values = np.array([row[TARGET] for row in rows], dtype=float)

	estimator = LinearRegression()
	estimator.fit(x_values, y_values)
	predictions = estimator.predict(x_values)

	r2 = float(r2_score(y_values, predictions))
	rmse = float(np.sqrt(mean_squared_error(y_values, predictions)))
	coefficients = [float(estimator.intercept_), *[float(value) for value in estimator.coef_]]

	return TrainedModel(coefficients=coefficients, estimator=estimator, r2=r2, rmse=rmse, rows=len(rows))


def predict_price(model: TrainedModel, values: dict[str, float]) -> float:
	inputs = np.array([[values[feature] for feature in FEATURES]], dtype=float)
	return float(model.estimator.predict(inputs)[0])


class PredictionApp:
	def __init__(self, root: tk.Tk) -> None:
		self.root = root
		self.root.title("Modelo de prediccion con interfaz")
		self.root.geometry("840x610")
		self.root.minsize(760, 540)

		self.dataset: list[dict[str, float]] = []
		self.model: TrainedModel | None = None
		self.entries: dict[str, ttk.Entry] = {}
		self.status_var = tk.StringVar(value="Carga datos de ejemplo o un CSV para empezar.")
		self.metrics_var = tk.StringVar(value="Modelo sin entrenar")

		self._build_ui()
		self.load_default_dataset(auto_train=True)

	def _build_ui(self) -> None:
		container = ttk.Frame(self.root, padding=16)
		container.pack(fill="both", expand=True)
		container.columnconfigure(0, weight=1)
		container.columnconfigure(1, weight=1)
		container.rowconfigure(3, weight=1)

		title = ttk.Label(container, text="Prediccion de precio de vivienda", font=("Segoe UI", 18, "bold"))
		title.grid(row=0, column=0, columnspan=2, sticky="w")

		description = ttk.Label(
			container,
			text="Entrena un modelo de regresion lineal con CSV propio o con `USA Housing Dataset`.",
			wraplength=760,
		)
		description.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 12))

		control_frame = ttk.LabelFrame(container, text="Datos y entrenamiento", padding=12)
		control_frame.grid(row=2, column=0, sticky="nsew", padx=(0, 8), pady=(0, 12))
		control_frame.columnconfigure(0, weight=1)

		ttk.Button(control_frame, text="Cargar dataset por defecto", command=lambda: self.load_default_dataset(auto_train=True)).grid(row=0, column=0, sticky="ew", pady=4)
		ttk.Button(control_frame, text="Cargar CSV", command=self.load_csv).grid(row=1, column=0, sticky="ew", pady=4)
		ttk.Button(control_frame, text="Entrenar modelo", command=self.train_model).grid(row=2, column=0, sticky="ew", pady=4)

		prediction_frame = ttk.LabelFrame(container, text="Variables de entrada", padding=12)
		prediction_frame.grid(row=2, column=1, sticky="nsew", padx=(8, 0), pady=(0, 12))
		prediction_frame.columnconfigure(1, weight=1)

		labels = {
			"area": "Area (m²)",
			"habitaciones": "Habitaciones",
			"edad": "Edad del inmueble",
			"distancia": "Distancia al centro (km)",
		}
		default_values = {"area": "85", "habitaciones": "3", "edad": "8", "distancia": "5"}

		for row_index, feature in enumerate(FEATURES):
			ttk.Label(prediction_frame, text=labels[feature]).grid(row=row_index, column=0, sticky="w", pady=6)
			entry = ttk.Entry(prediction_frame)
			entry.grid(row=row_index, column=1, sticky="ew", pady=6, padx=(8, 0))
			entry.insert(0, default_values[feature])
			self.entries[feature] = entry

		ttk.Button(prediction_frame, text="Predecir", command=self.make_prediction).grid(
			row=len(FEATURES), column=0, columnspan=2, sticky="ew", pady=(10, 4)
		)

		summary_frame = ttk.LabelFrame(container, text="Estado", padding=12)
		summary_frame.grid(row=3, column=0, sticky="nsew", padx=(0, 8))
		summary_frame.columnconfigure(0, weight=1)

		ttk.Label(summary_frame, textvariable=self.status_var, wraplength=350).grid(row=0, column=0, sticky="w")
		ttk.Label(summary_frame, textvariable=self.metrics_var, wraplength=350).grid(row=1, column=0, sticky="w", pady=(10, 0))

		log_frame = ttk.LabelFrame(container, text="Resultados", padding=12)
		log_frame.grid(row=3, column=1, sticky="nsew", padx=(8, 0))
		log_frame.columnconfigure(0, weight=1)
		log_frame.rowconfigure(0, weight=1)

		self.output = tk.Text(log_frame, height=14, wrap="word", font=("Consolas", 10))
		self.output.grid(row=0, column=0, sticky="nsew")
		scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.output.yview)
		scrollbar.grid(row=0, column=1, sticky="ns")
		self.output.configure(yscrollcommand=scrollbar.set)
		self.output.insert("1.0", "La aplicacion mostrara aqui el historial de entrenamiento y prediccion.\n")
		self.output.configure(state="disabled")

	def log(self, message: str) -> None:
		self.output.configure(state="normal")
		self.output.insert("end", f"{message}\n")
		self.output.see("end")
		self.output.configure(state="disabled")

	def load_default_dataset(self, auto_train: bool = False) -> None:
		if not DEFAULT_DATASET_PATH.exists():
			messagebox.showerror("Dataset no encontrado", f"No se encontro dataset por defecto en:\n{DEFAULT_DATASET_PATH}")
			self.log(f"No se encontro dataset por defecto en: {DEFAULT_DATASET_PATH}")
			return
		try:
			self.dataset = load_csv_dataset(DEFAULT_DATASET_PATH)
		except ValueError as error:
			messagebox.showerror("Error en dataset por defecto", str(error))
			self.log(f"No se pudo cargar el dataset por defecto: {error}")
			return

		self.model = None
		self.status_var.set(f"Dataset por defecto cargado: {len(self.dataset)} filas.")
		self.metrics_var.set("Dataset cargado. Entrena el modelo para ver metricas.")
		self.log(f"Dataset por defecto cargado desde: {DEFAULT_DATASET_PATH}")
		if auto_train:
			self.train_model()

	def load_csv(self) -> None:
		path = filedialog.askopenfilename(
			title="Selecciona un archivo CSV",
			filetypes=[("CSV", "*.csv"), ("Todos los archivos", "*.*")],
		)
		if not path:
			return
		try:
			self.dataset = load_csv_dataset(path)
		except ValueError as error:
			messagebox.showerror("Error al cargar CSV", str(error))
			return

		self.status_var.set(f"CSV cargado correctamente: {len(self.dataset)} filas desde {Path(path).name}.")
		self.log(f"Se cargo el archivo CSV: {path}")
		self.model = None
		self.metrics_var.set("CSV cargado. Falta entrenar el modelo.")

	def train_model(self) -> None:
		if not self.dataset:
			messagebox.showwarning("Sin datos", "Carga datos de ejemplo o un archivo CSV antes de entrenar.")
			return
		try:
			self.model = fit_linear_regression(self.dataset)
		except ValueError as error:
			messagebox.showerror("No se pudo entrenar", str(error))
			return

		self.metrics_var.set(f"Filas: {self.model.rows} | R²: {self.model.r2:.4f} | RMSE: {self.model.rmse:,.2f}")
		coefficients_text = ", ".join(
			f"{name}={value:,.2f}" for name, value in zip(["intercepto", *FEATURES], self.model.coefficients)
		)
		self.log("Modelo entrenado correctamente.")
		self.log(f"Coeficientes: {coefficients_text}")

	def get_input_values(self) -> dict[str, float]:
		return {feature: parse_float(self.entries[feature].get(), feature) for feature in FEATURES}

	def make_prediction(self) -> None:
		if self.model is None:
			messagebox.showwarning("Modelo no entrenado", "Entrena el modelo antes de predecir.")
			return
		try:
			values = self.get_input_values()
		except ValueError as error:
			messagebox.showerror("Datos invalidos", str(error))
			return

		prediction = predict_price(self.model, values)
		detail = (
			f"Prediccion estimada: ${prediction:,.2f} | "
			f"Area={values['area']}, Habitaciones={values['habitaciones']}, "
			f"Edad={values['edad']}, Distancia={values['distancia']}"
		)
		self.status_var.set("Prediccion calculada correctamente.")
		self.log(detail)
		messagebox.showinfo("Resultado de la prediccion", f"Precio estimado:\n${prediction:,.2f}")


def run_self_test() -> str:
	if not DEFAULT_DATASET_PATH.exists():
		raise FileNotFoundError(f"No se encontro dataset por defecto en: {DEFAULT_DATASET_PATH}")

	dataset = load_csv_dataset(DEFAULT_DATASET_PATH)
	dataset_name = DEFAULT_DATASET_PATH.name
	model = fit_linear_regression(dataset)
	example = {"area": 88.0, "habitaciones": 3.0, "edad": 6.0, "distancia": 4.7}
	prediction = predict_price(model, example)
	return (
		"Autotest correcto\n"
		f"Dataset: {dataset_name}\n"
		f"Filas: {model.rows}\n"
		f"R2: {model.r2:.4f}\n"
		f"RMSE: {model.rmse:.2f}\n"
		f"Prediccion demo: ${prediction:,.2f}"
	)


def build_argument_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Modelo de prediccion con interfaz grafica.")
	parser.add_argument("--self-test", action="store_true", help="Ejecuta una validacion rapida por consola.")
	return parser


def main() -> None:
	parser = build_argument_parser()
	args = parser.parse_args()

	if args.self_test:
		print(run_self_test())
		return

	root = tk.Tk()
	app = PredictionApp(root)
	app.log("Interfaz lista. Puedes entrenar con datos de ejemplo o cargar tu CSV.")
	root.mainloop()


if __name__ == "__main__":
	main()

