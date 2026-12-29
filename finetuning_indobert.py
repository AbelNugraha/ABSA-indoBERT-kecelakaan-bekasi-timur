"""Fine-tuning IndoBERT untuk ABSA KRL Bekasi Timur.

Melatih dua model `indobert-base-p2` secara terpisah pada himpunan data yang
sama: satu untuk klasifikasi sentimen (3 kelas) dan satu untuk klasifikasi
aspek (5 kelas). Ketidakseimbangan kelas ditangani dengan class weights pada
fungsi loss.

Cara menjalankan:
    python finetuning_indobert.py                  # kedua task
    python finetuning_indobert.py --task sentimen  # hanya sentimen
    python finetuning_indobert.py --task aspek     # hanya aspek

Masukan  : data/dataset_anotasi_ABSA_abel_clean.xlsx (hasil preprocessing.py)
Keluaran : folder output/ (atau Google Drive bila dijalankan di Colab):
    model_sentimen/, model_aspek/, laporan_sentimen.json, laporan_aspek.json,
    test_set_sentimen.csv, test_set_aspek.csv
Salin laporan_*.json ke folder utama repository untuk visualisasi_bab4.py.

Kebutuhan GPU disarankan (mis. Google Colab). Lihat requirements.txt.
"""

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from config import (
    ASPEK2ID,
    COLAB_OUTPUT_DIR,
    ID2ASPEK,
    ID2SENTIMEN,
    MODEL_NAME,
    OUTPUT_DIR,
    SEED,
    SENTIMEN2ID,
)
from data_utils import (
    dataset_aspek,
    dataset_sentimen,
    muat_dataset_beranotasi,
    siapkan_data_model,
    split_data,
)

# =============================================================================
# HYPERPARAMETER
# =============================================================================

HYPERPARAMETER = {
    "max_length": 128,
    "num_epochs": 5,
    "batch_size": 16,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "early_stopping_patience": 2,
    "logging_steps": 50,
    "save_total_limit": 2,
}


# =============================================================================
# PERSIAPAN LINGKUNGAN
# =============================================================================

def cek_perangkat():
    """Memilih GPU bila tersedia, lalu menampilkan infonya."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM: {vram:.1f} GB")
    return device


def siapkan_penyimpanan():
    """Menentukan folder keluaran.

    Di Google Colab, Google Drive di-mount dan model disimpan di
    `COLAB_OUTPUT_DIR`. Di luar Colab, dipakai `OUTPUT_DIR` dari config.py.
    """
    try:
        from google.colab import drive  # hanya ada di Colab
        drive.mount("/content/drive")
        folder = COLAB_OUTPUT_DIR
    except ImportError:
        folder = OUTPUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Model akan disimpan di: {folder}")
    return folder


# =============================================================================
# DATASET, CLASS WEIGHTS, TRAINER, METRIK
# =============================================================================

class ABSADataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def get_class_weights(y_train, num_labels, device):
    """Menghitung class weights ('balanced') untuk ketidakseimbangan kelas."""
    classes = np.arange(num_labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    print(f"  Class weights: {weights}")
    return torch.tensor(weights, dtype=torch.float).to(device)


class WeightedTrainer(Trainer):
    """Trainer dengan CrossEntropyLoss berbobot kelas."""

    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
    }


# =============================================================================
# FINE-TUNING SATU TASK
# =============================================================================

def train_model(df_task, id2label, label2id, task_name, save_path,
                num_labels, tokenizer, device, hp=HYPERPARAMETER):
    """Fine-tuning IndoBERT untuk satu task, lalu evaluasi pada test set.

    Args:
        df_task    : DataFrame dengan kolom preprocessed_text dan label
        id2label   : dict id -> nama label
        label2id   : dict nama label -> id
        task_name  : "sentimen" atau "aspek" (untuk nama file dan log)
        save_path  : folder penyimpanan model dan laporan
        num_labels : jumlah kelas
        tokenizer  : tokenizer IndoBERT
        device     : perangkat torch
        hp         : dict hyperparameter (lihat HYPERPARAMETER)

    Returns:
        (trainer, model, laporan) dengan laporan berupa dict metrik evaluasi
    """
    print(f"\n{'=' * 60}")
    print(f"  FINE-TUNING INDOBERT - TASK: {task_name.upper()}")
    print(f"{'=' * 60}")

    # 1. Split data
    print("\n[1/6] Splitting data (70/15/15 stratified)...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df_task["preprocessed_text"].tolist(),
        df_task["label"].tolist(),
    )

    # Simpan test set untuk evaluasi lanjutan
    test_data = pd.DataFrame({"text": X_test, "label": y_test})
    test_data.to_csv(save_path / f"test_set_{task_name}.csv",
                     index=False, encoding="utf-8-sig")

    # 2. Class weights
    print("\n[2/6] Menghitung class weights...")
    class_weights = get_class_weights(y_train, num_labels, device)

    # 3. Dataset
    print("\n[3/6] Tokenisasi dan pembuatan dataset...")
    max_length = hp["max_length"]
    train_dataset = ABSADataset(X_train, y_train, tokenizer, max_length)
    val_dataset = ABSADataset(X_val, y_val, tokenizer, max_length)
    test_dataset = ABSADataset(X_test, y_test, tokenizer, max_length)
    print(f"  Train dataset: {len(train_dataset)} sampel")
    print(f"  Val dataset  : {len(val_dataset)} sampel")
    print(f"  Test dataset : {len(test_dataset)} sampel")

    # 4. Model
    print(f"\n[4/6] Loading model IndoBERT ({MODEL_NAME})...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    ).to(device)
    print("  Model berhasil di-load!")

    training_args = TrainingArguments(
        output_dir=str(save_path / f"checkpoints_{task_name}"),
        num_train_epochs=hp["num_epochs"],
        per_device_train_batch_size=hp["batch_size"],
        per_device_eval_batch_size=hp["batch_size"],
        warmup_steps=hp["warmup_steps"],
        weight_decay=hp["weight_decay"],
        learning_rate=hp["learning_rate"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=hp["logging_steps"],
        save_total_limit=hp["save_total_limit"],
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=hp["early_stopping_patience"])],
    )

    # 5. Training
    print(f"\n[5/6] Mulai training ({hp['num_epochs']} epoch, "
          f"batch size {hp['batch_size']})...")
    print(f"  Learning rate  : {hp['learning_rate']}")
    print(f"  Weight decay   : {hp['weight_decay']}")
    print(f"  Warmup steps   : {hp['warmup_steps']}")
    print(f"  Early stopping : patience={hp['early_stopping_patience']}")
    print()
    trainer.train()

    # Simpan model terbaik
    model_path = save_path / f"model_{task_name}"
    trainer.save_model(str(model_path))
    tokenizer.save_pretrained(str(model_path))
    print(f"\n  [OK] Model tersimpan di: {model_path}")

    # 6. Evaluasi pada test set
    print("\n[6/6] Evaluasi pada test set...")
    predictions_raw = trainer.predict(test_dataset)
    preds = np.argmax(predictions_raw.predictions, axis=-1)
    labels = predictions_raw.label_ids

    label_names = [id2label[i] for i in range(num_labels)]

    print(f"\n{'-' * 60}")
    print(f"  HASIL EVALUASI - {task_name.upper()}")
    print(f"{'-' * 60}")
    report = classification_report(
        labels, preds,
        target_names=label_names,
        digits=4,
    )
    print(report)

    cm = confusion_matrix(labels, preds)
    print("  Confusion Matrix:")
    print(f"  Label urutan: {label_names}")
    print(cm)

    laporan = {
        "task": task_name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": MODEL_NAME,
        "num_labels": num_labels,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "label_names": label_names,
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }

    path_laporan = save_path / f"laporan_{task_name}.json"
    with open(path_laporan, "w", encoding="utf-8") as f:
        json.dump(laporan, f, ensure_ascii=False, indent=2)

    print(f"\n  Laporan disimpan di: {path_laporan}")
    print(f"{'=' * 60}")

    return trainer, model, laporan


# =============================================================================
# RINGKASAN
# =============================================================================

def cetak_ringkasan(hasil, folder_simpan):
    """Mencetak ringkasan hasil dari dict {nama_task: laporan}."""
    print("\n" + "=" * 60)
    print("  RINGKASAN HASIL FINE-TUNING INDOBERT")
    print("  ABSA KAI BEKASI TIMUR 2026")
    print("=" * 60)
    print(f"\nMODEL DASAR: {MODEL_NAME}")
    print("SPLIT DATA : 70% train / 15% val / 15% test (stratified)")

    for nomor, (nama, laporan) in enumerate(hasil.items(), start=1):
        print(f"\nTASK {nomor} - {nama.upper()}:")
        print(f"  Data training : {laporan['train_size']} tweet")
        print(f"  Data test     : {laporan['test_size']} tweet")
        print(f"  Accuracy      : {laporan['accuracy']:.4f}")
        print(f"  F1 Macro      : {laporan['f1_macro']:.4f}")
        print(f"  F1 Weighted   : {laporan['f1_weighted']:.4f}")

    print(f"\nSemua file tersimpan di: {folder_simpan}")
    print("   model_sentimen/, model_aspek/")
    print("   laporan_sentimen.json, laporan_aspek.json")
    print("   test_set_sentimen.csv, test_set_aspek.csv")
    print("=" * 60)


# =============================================================================
# FUNGSI UTAMA
# =============================================================================

def baca_argumen():
    parser = argparse.ArgumentParser(
        description="Fine-tuning IndoBERT untuk sentimen dan/atau aspek.")
    parser.add_argument(
        "--task", choices=["sentimen", "aspek", "semua"], default="semua",
        help="task yang dilatih (default: semua)")
    return parser.parse_args()


def main():
    args = baca_argumen()

    device = cek_perangkat()
    folder_simpan = siapkan_penyimpanan()

    print("Loading dataset...")
    df = muat_dataset_beranotasi()
    data = siapkan_data_model(df)

    # Kedua task dilatih pada himpunan baris yang sama. Baris berlabel aspek
    # `tidak_relevan` tersaring dari kedua task (lihat data_utils.filter_berlabel).
    print(f"\nDataset model: {len(data)} baris "
          "(kedua task memakai himpunan data yang sama)")
    print("\nDistribusi Sentimen:")
    print(data["sentimen_final"].value_counts())
    print("\nDistribusi Aspek:")
    print(data["aspek_final"].value_counts())

    print(f"\nMapping sentimen: {SENTIMEN2ID}")
    print(f"Mapping aspek   : {ASPEK2ID}")

    print(f"\nLoading tokenizer dari: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Tokenizer berhasil di-load!")

    hasil = {}

    if args.task in ("sentimen", "semua"):
        print("\nMemulai Task: Klasifikasi Sentimen")
        _, _, laporan = train_model(
            df_task=dataset_sentimen(data),
            id2label=ID2SENTIMEN,
            label2id=SENTIMEN2ID,
            task_name="sentimen",
            save_path=folder_simpan,
            num_labels=len(SENTIMEN2ID),
            tokenizer=tokenizer,
            device=device,
        )
        hasil["sentimen"] = laporan
        print("\n[OK] Task SENTIMEN selesai")
        print(f"   Accuracy : {laporan['accuracy']:.4f}")
        print(f"   F1 Macro : {laporan['f1_macro']:.4f}")

    if args.task in ("aspek", "semua"):
        print("\nMemulai Task: Klasifikasi Aspek")
        _, _, laporan = train_model(
            df_task=dataset_aspek(data),
            id2label=ID2ASPEK,
            label2id=ASPEK2ID,
            task_name="aspek",
            save_path=folder_simpan,
            num_labels=len(ASPEK2ID),
            tokenizer=tokenizer,
            device=device,
        )
        hasil["aspek"] = laporan
        print("\n[OK] Task ASPEK selesai")
        print(f"   Accuracy : {laporan['accuracy']:.4f}")
        print(f"   F1 Macro : {laporan['f1_macro']:.4f}")

    cetak_ringkasan(hasil, folder_simpan)


if __name__ == "__main__":
    main()
