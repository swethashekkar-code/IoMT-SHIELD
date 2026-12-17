
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "step05_arpo"
    / "selected_data"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "step06_st_tabtransformer"
)

OUTPUT_DIR = RESULTS_DIR / "embeddings"
MODEL_DIR = RESULTS_DIR / "models"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42

TRAIN_SAMPLE_SIZE = 100000

EMBEDDING_DIM = 32
NUM_HEADS = 2
NUM_LAYERS = 1
FEED_FORWARD_DIM = 64
DROPOUT = 0.10

EPOCHS = 5
BATCH_SIZE = 256
LEARNING_RATE = 0.001

VALIDATION_SIZE = 0.20

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


def header(text):

    print()
    print("=" * 70)
    print(text)
    print("=" * 70)


def find_label(columns):

    for column in columns:

        if str(column).lower().strip() == "label":
            return column

    for column in columns:

        name = str(column).lower()

        if "label" in name or "class" in name:
            return column

    return None


class SimpleDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return (
            self.X[index],
            self.y[index]
        )


class STTabTransformer(nn.Module):

    def __init__(
        self,
        num_features,
        num_classes
    ):

        super().__init__()

        self.value_projection = nn.Linear(
            1,
            EMBEDDING_DIM
        )

        self.spatial_embedding = nn.Parameter(
            torch.randn(
                1,
                num_features,
                EMBEDDING_DIM
            ) * 0.02
        )

        self.temporal_embedding = nn.Parameter(
            torch.randn(
                1,
                num_features,
                EMBEDDING_DIM
            ) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBEDDING_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=FEED_FORWARD_DIM,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_LAYERS
        )

        self.representation = nn.Sequential(

            nn.Linear(
                EMBEDDING_DIM,
                EMBEDDING_DIM
            ),

            nn.GELU()
        )

        self.classifier = nn.Linear(
            EMBEDDING_DIM,
            num_classes
        )

    def forward(
        self,
        x,
        return_embedding=False
    ):

        x = x.unsqueeze(-1)

        tokens = self.value_projection(x)

        tokens = (
            tokens
            + self.spatial_embedding
            + self.temporal_embedding
        )

        tokens = self.transformer(tokens)

        pooled = tokens.mean(dim=1)

        embedding = self.representation(
            pooled
        )

        logits = self.classifier(
            embedding
        )

        if return_embedding:
            return logits, embedding

        return logits


def load_data(file_path):

    print()
    print(f"Loading: {file_path.name}")

    df = pd.read_csv(
        file_path,
        low_memory=False
    )

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns):,}")

    return df


def prepare_data(
    df,
    label_column
):

    X = df.drop(
        columns=[label_column]
    ).copy()

    y = (
        df[label_column]
        .fillna("UNKNOWN")
        .astype(str)
    )

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(
        X.median(
            numeric_only=True
        )
    )

    X = X.fillna(0)

    encoder = LabelEncoder()

    y = encoder.fit_transform(y)

    return (
        X.astype(np.float32),
        y,
        encoder
    )


def get_training_sample(
    X,
    y
):

    if len(X) <= TRAIN_SAMPLE_SIZE:

        print(
            f"Using all {len(X):,} actual rows."
        )

        return X, y

    print()
    print(f"Full rows       : {len(X):,}")
    print(f"Training sample : {TRAIN_SAMPLE_SIZE:,}")

    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=TRAIN_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(
        "Only actual CICIoMT2024 observations "
        "are used for training."
    )

    return (
        X_sample.reset_index(drop=True),
        np.asarray(y_sample)
    )


def train_model(
    model,
    train_loader,
    val_loader
):

    header("ST-TABTRANSFORMER TRAINING")

    print("Training ST-TabTransformer...")

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    best_loss = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            output = model(X_batch)

            loss = criterion(
                output,
                y_batch
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item()
                * len(X_batch)
            )

            prediction = output.argmax(dim=1)

            correct += (
                prediction == y_batch
            ).sum().item()

            total += len(X_batch)

        train_loss = total_loss / total
        train_accuracy = correct / total

        model.eval()

        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)

                output = model(X_batch)

                loss = criterion(
                    output,
                    y_batch
                )

                val_loss += (
                    loss.item()
                    * len(X_batch)
                )

                prediction = output.argmax(dim=1)

                val_correct += (
                    prediction == y_batch
                ).sum().item()

                val_total += len(X_batch)

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        history.append({

            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy
        })

        if val_loss < best_loss:

            best_loss = val_loss

            best_state = {
                key: value.cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:

        model.load_state_dict(best_state)

    return (
        model,
        pd.DataFrame(history)
    )


def extract_embeddings(
    model,
    X
):

    header("EXTRACTING EMBEDDINGS")

    model.eval()

    dataset = torch.tensor(
        X.values,
        dtype=torch.float32
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    embeddings = []

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(DEVICE)

            _, embedding = model(
                batch,
                return_embedding=True
            )

            embeddings.append(
                embedding.cpu().numpy()
            )

    return np.vstack(embeddings)


def process_dataset(file_path):

    header(f"ST-TABTRANSFORMER: {file_path.name}")

    df = load_data(file_path)

    label_column = find_label(df.columns)

    if label_column is None:
        raise ValueError("Label column not found.")

    print(f"Label column: {label_column}")

    X, y, label_encoder = prepare_data(
        df,
        label_column
    )

    print(f"Input features: {X.shape[1]}")
    print(f"Target classes: {len(label_encoder.classes_)}")

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X
    ).astype(np.float32)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=X.columns
    )

    X_sample, y_sample = get_training_sample(
        X_scaled,
        y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_sample,
        y_sample,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_sample
    )

    train_dataset = SimpleDataset(
        X_train.values,
        y_train
    )

    val_dataset = SimpleDataset(
        X_val.values,
        y_val
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = STTabTransformer(
        num_features=X.shape[1],
        num_classes=len(label_encoder.classes_)
    )

    print()
    print(f"Device: {DEVICE}")
    print(f"Embedding dimension: {EMBEDDING_DIM}")
    print(f"Transformer layers: {NUM_LAYERS}")

    model, history = train_model(
        model,
        train_loader,
        val_loader
    )

    model_path = (
        MODEL_DIR
        / f"{file_path.stem}_ST_TabTransformer.pt"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_features": X.shape[1],
            "num_classes": len(label_encoder.classes_),
            "feature_names": list(X.columns),
            "label_classes": list(label_encoder.classes_)
        },
        model_path
    )


header("STEP 06.1 - FINDING ARPO OUTPUT")

if not INPUT_DIR.exists():

    raise FileNotFoundError(
        f"ARPO output not found:\n{INPUT_DIR}"
    )

input_files = sorted(
    INPUT_DIR.glob("*_ARPO.csv")
)

if not input_files:

    raise FileNotFoundError(
        f"No ARPO CSV found in:\n{INPUT_DIR}"
    )

print(f"ARPO datasets found: {len(input_files)}")

for file in input_files:
    print("  -", file.name)


header("STEP 06.2 - RUNNING ST-TABTRANSFORMER")

results = []

for file_path in input_files:

    results.append(
        process_dataset(file_path)
    )


header("MODULE 06 COMPLETED")

print("Module 06 finished successfully.")
print("=" * 70)
