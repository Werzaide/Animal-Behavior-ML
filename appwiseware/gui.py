"""Qt desktop UI for CSV inspection, manual selection and asynchronous training."""
from pathlib import Path
import sys

from PyQt5 import QtCore, QtWidgets
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .data import CLASSES, read_recording, split_csv
from .features import create_windows
from .training import TrainingConfig, train


class TrainingWorker(QtCore.QThread):
    completed = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, windows, config, output, parent=None):
        super().__init__(parent)
        self.windows, self.config, self.output = windows, config, output

    def run(self):
        try:
            self.completed.emit(str(train(self.windows, self.config, self.output).resolve()))
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AppWiseWare · Animal Behaviour Lab")
        self.resize(1150, 780)
        self.paths, self.windows, self.worker = [], [], None
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        title = QtWidgets.QLabel("Animal Behaviour Lab")
        title.setStyleSheet("font-size: 24px; font-weight: bold;")
        layout.addWidget(title)
        toolbar = QtWidgets.QHBoxLayout()
        self.open_btn = QtWidgets.QPushButton("Abrir CSV…")
        self.open_btn.clicked.connect(self.open_files)
        self.split_btn = QtWidgets.QPushButton("Exportar classes…")
        self.split_btn.clicked.connect(self.export_classes)
        self.rebuild_btn = QtWidgets.QPushButton("Recriar janelas")
        self.rebuild_btn.clicked.connect(self.rebuild)
        self.seconds = QtWidgets.QDoubleSpinBox(); self.seconds.setRange(.1, 60); self.seconds.setValue(2)
        self.rate = QtWidgets.QDoubleSpinBox(); self.rate.setRange(1, 1000); self.rate.setValue(20)
        self.label_column = QtWidgets.QComboBox(); self.label_column.addItems(["expected", "class"])
        for widget in (self.open_btn, self.split_btn, QtWidgets.QLabel("Janela (s)"), self.seconds, QtWidgets.QLabel("Hz"), self.rate, QtWidgets.QLabel("Classe"), self.label_column, self.rebuild_btn):
            toolbar.addWidget(widget)
        layout.addLayout(toolbar)
        splitter = QtWidgets.QSplitter()
        layout.addWidget(splitter, 1)
        left = QtWidgets.QWidget(); left_layout = QtWidgets.QVBoxLayout(left)
        left_layout.addWidget(QtWidgets.QLabel("Janelas incluídas no treino"))
        self.list = QtWidgets.QListWidget(); left_layout.addWidget(self.list)
        self.list.currentRowChanged.connect(self.plot)
        self.list.itemChanged.connect(self.update_count)
        check_row = QtWidgets.QHBoxLayout(); left_layout.addLayout(check_row)
        for title, state in (("Todas", QtCore.Qt.Checked), ("Nenhuma", QtCore.Qt.Unchecked)):
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(lambda _, s=state: self.set_all(s))
            check_row.addWidget(button)
        splitter.addWidget(left)
        self.figure = Figure(figsize=(7, 5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure); splitter.addWidget(self.canvas)
        splitter.setSizes([350, 800])
        controls = QtWidgets.QGroupBox("Treino e avaliação")
        form = QtWidgets.QFormLayout(controls)
        self.backend = QtWidgets.QComboBox(); self.backend.addItems(["keras", "forest"])
        self.strategy = QtWidgets.QComboBox(); self.strategy.addItems(["recording", "chronological"])
        self.fraction = QtWidgets.QSpinBox(); self.fraction.setRange(1, 99); self.fraction.setValue(70); self.fraction.setSuffix("%")
        self.epochs = QtWidgets.QSpinBox(); self.epochs.setRange(1, 2000); self.epochs.setValue(100)
        self.batch = QtWidgets.QSpinBox(); self.batch.setRange(1, 4096); self.batch.setValue(50)
        self.lr = QtWidgets.QDoubleSpinBox(); self.lr.setDecimals(6); self.lr.setRange(.000001, 1); self.lr.setValue(.0001)
        for label, widget in (("Modelo", self.backend), ("Divisão", self.strategy), ("Treino", self.fraction), ("Épocas", self.epochs), ("Batch size", self.batch), ("Learning rate", self.lr)):
            form.addRow(label, widget)
        self.train_btn = QtWidgets.QPushButton("Treinar janelas selecionadas…")
        self.train_btn.clicked.connect(self.start_training); form.addRow(self.train_btn)
        layout.addWidget(controls)
        self.status = QtWidgets.QLabel("Abre um ou mais CSV para começar."); layout.addWidget(self.status)
        self.window_config = None
        self.train_btn.setEnabled(False)
        self.setStyleSheet("QGroupBox { font-weight: bold; } QPushButton { padding: 6px; }")

    def error(self, message):
        QtWidgets.QMessageBox.warning(self, "AppWiseWare", str(message))

    def open_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Escolher gravações", "", "CSV (*.csv)")
        if paths:
            self.paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
            self.rebuild()

    def rebuild(self):
        self.windows = []
        self.list.clear()
        self.figure.clear(); self.canvas.draw_idle()
        self.window_config = None
        try:
            settings = (self.seconds.value(), self.rate.value(), self.label_column.currentText())
            self.windows = [w for path in self.paths for w in create_windows(read_recording(path, settings[2]), *settings[:2])]
            self.window_config = settings
        except (OSError, ValueError) as exc:
            self.error(exc)
        self.list.blockSignals(True)
        for w in self.windows:
            item = QtWidgets.QListWidgetItem(f"{w.source.name} · {CLASSES[w.label]} · {w.start}")
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.update_count()
        if self.windows:
            self.list.setCurrentRow(0)

    def selected(self):
        return [w for i, w in enumerate(self.windows) if self.list.item(i).checkState() == QtCore.Qt.Checked]

    def update_count(self, *_):
        n = len(self.selected()) if self.list.count() == len(self.windows) else 0
        self.status.setText(f"{n} de {len(self.windows)} janelas selecionadas.")
        self.train_btn.setEnabled(n > 0 and not (self.worker and self.worker.isRunning()))

    def set_all(self, state):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(state)
        self.list.blockSignals(False); self.update_count()

    def plot(self, index):
        if not 0 <= index < len(self.windows):
            return
        w = self.windows[index]
        self.figure.clear()
        ax1, ax2 = self.figure.subplots(2, 1, sharex=True)
        time = [i / self.window_config[1] for i in range(len(w.values))]
        for i, name in enumerate(("X", "Y", "Z", "Magnitude")):
            ax1.plot(time, w.values[:, i], label=name)
        for i, name in enumerate(("dX", "dY", "dZ"), start=4):
            ax2.plot(time, w.values[:, i], label=name)
        ax1.set_title(CLASSES[w.label]); ax1.legend(loc="best"); ax2.legend(loc="best")
        ax2.set_xlabel("Tempo nominal (s)"); ax2.set_ylabel("Variação / ms")
        self.canvas.draw_idle()

    def export_classes(self):
        if not self.paths:
            self.error("Abre primeiro os CSV."); return
        output = QtWidgets.QFileDialog.getExistingDirectory(self, "Pasta de destino")
        if output:
            try:
                count = sum(len(split_csv(p, output, self.label_column.currentText())) for p in self.paths)
                self.status.setText(f"{count} CSV exportados.")
            except (OSError, ValueError) as exc:
                self.error(exc)

    def start_training(self):
        if self.window_config != (self.seconds.value(), self.rate.value(), self.label_column.currentText()):
            self.error("Os parâmetros mudaram. Recria as janelas antes do treino."); return
        output = QtWidgets.QFileDialog.getExistingDirectory(self, "Guardar resultados em")
        if not output:
            return
        config = TrainingConfig(seconds=self.seconds.value(), sample_rate=self.rate.value(), label_column=self.label_column.currentText(), train_fraction=self.fraction.value()/100, epochs=self.epochs.value(), batch_size=self.batch.value(), learning_rate=self.lr.value(), backend=self.backend.currentText(), split=self.strategy.currentText())
        self.worker = TrainingWorker(self.selected(), config, output, self)
        self.worker.completed.connect(self.training_done)
        self.worker.failed.connect(self.error)
        self.worker.finished.connect(self.training_finished)
        self.train_btn.setEnabled(False); self.open_btn.setEnabled(False); self.rebuild_btn.setEnabled(False); self.list.setEnabled(False)
        self.status.setText("Treino em execução…")
        self.worker.start()

    def training_done(self, path):
        QtWidgets.QMessageBox.information(self, "Treino concluído", f"Resultados guardados em:\n{path}")

    def training_finished(self):
        self.open_btn.setEnabled(True); self.rebuild_btn.setEnabled(True); self.list.setEnabled(True)
        self.worker.deleteLater(); self.worker = None
        self.update_count()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.error("Espera que o treino termine antes de fechar a aplicação."); event.ignore()
        else:
            event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow(); window.show()
    return app.exec_()
