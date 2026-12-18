import numpy as np
import pandas as pd
import torch

from src.data_loader import CLASSES, CLASS_TO_IDX, clean_label, prepare_labeled_dataframe, split_by_lot
from src.dataset import WaferDataset, create_dataloaders
from src.model import WaferCNN
from src.preprocessing import preprocess_wafer


def make_dataframe(rows_per_class=4):
    rows = []
    for class_index, label in enumerate(CLASSES):
        for repeat in range(rows_per_class):
            rows.append({
                "waferMap": np.array([[0, 1], [2, (class_index % 2) + 1]]),
                "lotName": f"lot-{class_index}-{repeat}",
                "failureType": np.array([label]),
            })
    rows.append({"waferMap": np.zeros((2, 2)), "lotName": "unlabeled-lot", "failureType": np.array([None], dtype=object)})
    return pd.DataFrame(rows)


def test_label_cleaning_and_encoding():
    assert clean_label(np.array([b" Center "])) == "Center"
    assert clean_label(np.array([None], dtype=object)) is None
    labeled = prepare_labeled_dataframe(make_dataframe())
    assert len(labeled) == 36
    # The fixture emits four consecutive wafers per class.
    assert labeled["label_id"].tolist() == np.repeat(np.arange(9), 4).tolist()
    assert CLASS_TO_IDX["none"] == 8


def test_preprocessing_shape_dtype_and_masks():
    image = preprocess_wafer(np.array([[0, 1, 2], [0, 2, 0]]), target_size=8)
    assert image.shape == (2, 8, 8)
    assert image.dtype == torch.float32
    assert set(torch.unique(image[0]).tolist()).issubset({0.0, 1.0})
    assert set(torch.unique(image[1]).tolist()).issubset({0.0, 1.0})
    assert image[1].sum() > 0
    assert torch.all(image[1] <= image[0])


def test_dataset_indexing_and_dataloader_batch_shape():
    labeled = prepare_labeled_dataframe(make_dataframe())
    train, val, test = split_by_lot(labeled)
    image, label = WaferDataset(train)[0]
    assert image.shape == (2, 64, 64)
    assert image.dtype == torch.float32
    assert label.dtype == torch.long
    train_loader, val_loader, test_loader = create_dataloaders(train, val, test, batch_size=4, num_workers=0)
    images, labels = next(iter(train_loader))
    assert images.shape == (4, 2, 64, 64)
    assert labels.shape == (4,)
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64
    assert all(len(loader.dataset) > 0 for loader in (train_loader, val_loader, test_loader))


def test_group_split_has_no_lot_overlap_and_all_classes():
    # A 15% partition of 36 single-wafer lots cannot contain nine classes.
    labeled = prepare_labeled_dataframe(make_dataframe(rows_per_class=60))
    train, val, test = split_by_lot(labeled)
    train_lots, val_lots, test_lots = (set(frame["lotName"]) for frame in (train, val, test))
    assert train_lots.isdisjoint(val_lots)
    assert train_lots.isdisjoint(test_lots)
    assert val_lots.isdisjoint(test_lots)
    for frame in (train, val, test):
        assert set(frame["label_id"]) == set(range(9))


def test_cnn_forward_propagation():
    output = WaferCNN().eval()(torch.randn(4, 2, 64, 64))
    assert output.shape == (4, 9)


def test_cnn_gpu_integration_when_available():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda:0")
    output = WaferCNN().to(device).eval()(torch.randn(4, 2, 64, 64, device=device))
    assert output.device == device
    assert output.shape == (4, 9)
