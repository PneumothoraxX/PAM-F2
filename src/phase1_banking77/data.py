"""Stratified dataset splits for BANKING77 (Phase 1)."""

from dataclasses import dataclass

from datasets import Dataset, load_dataset


@dataclass(frozen=True)
class Banking77Splits:
    """Container for stratified BANKING77 splits and class metadata."""

    train: Dataset
    val: Dataset
    test: Dataset
    option_names: list[str]

    @property
    def num_options(self) -> int:
        return len(self.option_names)


def load_banking77_splits(
    val_ratio: float = 0.2,
    seed: int = 42,
    dataset_name: str = "PolyAI/banking77",
) -> Banking77Splits:
    """Load BANKING77 and carve a stratified validation split from train.

    The validation split stays untouched during LoRA training so post-hoc
    temperature scaling (L-BFGS) runs on independent held-out samples.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}")
    
    # Descarga o lee desde la caché local el dataset desde Hugging Face Hub
    raw = load_dataset(dataset_name)
    label_feature = raw["train"].features["label"]
    option_names = list(label_feature.names)

    split = raw["train"].train_test_split(
        test_size=val_ratio,
        seed=seed,
        stratify_by_column="label",
    )

    return Banking77Splits(
        train=split["train"],
        val=split["test"],
        test=raw["test"],
        option_names=option_names,
    )


def _preview() -> None:
    splits = load_banking77_splits(val_ratio=0.2, seed=42)
    total = len(splits.train) + len(splits.val) + len(splits.test)
    print(f"Dataset BANKING77 cargado ({splits.num_options} clases, {total} consultas)")
    print(
        f"Splits -> train: {len(splits.train)}, "
        f"val: {len(splits.val)}, test: {len(splits.test)}"
    )
    sample_row = splits.train[0]
    print(
        f"Ejemplo crudo [0]: '{sample_row['text']}' -> "
        f"label={sample_row['label']} ({splits.option_names[sample_row['label']]})"
    )


if __name__ == "__main__":
    _preview()
