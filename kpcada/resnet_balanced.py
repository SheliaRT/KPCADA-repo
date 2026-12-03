"""ResNet-50 classifier on DeepInsight-style images with class-balanced mini-batches (source-only training).

Same protocol as resnet_baseline.train_eval_resnet50 (stratified SOURCE validation split, checkpoint and
learning-rate schedule driven by source-validation balanced accuracy, target images only scored), with one
difference in how class imbalance is handled:

    resnet_baseline : random mini-batches + class-weighted cross-entropy
    resnet_balanced : class-balanced mini-batches (BalancedBatchSampler) + unweighted cross-entropy

Only one correction is applied; combining balanced batches with a class-weighted loss would over-correct
toward the minority class.
"""
import copy
from typing import Dict, Iterator, List, Optional

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Sampler

from .resnet_baseline import _predict, _to_tensor


class BalancedBatchSampler(Sampler[List[int]]):
    """Yields mini-batches with (as near as possible) the same number of samples from every class.

    Each class is drawn from its own shuffled index list without replacement; when a class runs out it is
    reshuffled and reused, so minority-class samples are repeated within an epoch while majority-class samples
    are each seen once per pass through that class (a pass may span several epochs; positions carry over). When batch_size is not divisible by the number of classes, the
    remaining slots go to randomly chosen classes (a different choice per batch).

    labels      : integer class labels of the training samples (positions are the indices yielded)
    batch_size  : samples per batch; must be >= number of classes
    n_batches   : batches per epoch; default ceil(n_samples / batch_size), i.e. as many steps as an ordinary epoch
    seed        : seed of the sampler's own generator (independent of torch's global RNG)
    """

    def __init__(self, labels, batch_size: int, n_batches: Optional[int] = None, seed: int = 0):
        labels = np.asarray(labels)
        self.classes = np.unique(labels)
        if batch_size < len(self.classes):
            raise ValueError(f"batch_size ({batch_size}) must be >= number of classes ({len(self.classes)})")
        self.class_idx = [np.flatnonzero(labels == c) for c in self.classes]
        self.batch_size = batch_size
        self.n_batches = n_batches or int(np.ceil(len(labels) / batch_size))
        self.rng = np.random.default_rng(seed)
        # per-class shuffled pools and read positions persist across epochs, so a majority class larger than
        # one epoch's share is cycled through in full over successive epochs instead of being resampled
        self._pools = [self.rng.permutation(idx) for idx in self.class_idx]
        self._pos = [0] * len(self.classes)

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self) -> Iterator[List[int]]:
        n_cls = len(self.classes)
        pools, pos = self._pools, self._pos
        base, extra = divmod(self.batch_size, n_cls)
        for _ in range(self.n_batches):
            per_class = np.full(n_cls, base)
            per_class[self.rng.choice(n_cls, extra, replace=False)] += 1
            batch = []
            for c in range(n_cls):
                for _ in range(per_class[c]):
                    if pos[c] == len(pools[c]):           # class exhausted: reshuffle and start again
                        pools[c], pos[c] = self.rng.permutation(self.class_idx[c]), 0
                    batch.append(int(pools[c][pos[c]]))
                    pos[c] += 1
            self.rng.shuffle(batch)
            yield batch


def _predict_proba(net: nn.Module, x: torch.Tensor, device, batch_size: int = 32) -> np.ndarray:
    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            probs.append(torch.softmax(net(x[i:i + batch_size].to(device)), dim=1).cpu())
    return torch.cat(probs).numpy()


def train_eval_resnet50_balanced(
    images_train: np.ndarray,
    y_train: np.ndarray,
    eval_sets: Dict[str, "tuple[np.ndarray, np.ndarray]"],
    *,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-4,
    val_size: float = 0.2,
    pretrained: bool = True,
    seed: int = 0,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Train ResNet-50 on (images_train, y_train) with class-balanced batches; score every set in eval_sets.

    Same arguments and return value as resnet_baseline.train_eval_resnet50. Each scored set additionally
    reports "auc" (binary: ROC AUC of the second class; multiclass: one-vs-rest macro AUC; NaN when the set
    contains a single class) and "class_counts" (true class counts, in the order of "classes").
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))

    le = LabelEncoder().fit(np.concatenate([y_train] + [y for _, y in eval_sets.values()]))
    n_classes = len(le.classes_)
    y_enc = le.transform(y_train)
    idx_tr, idx_val = train_test_split(np.arange(len(y_enc)), test_size=val_size, stratify=y_enc, random_state=seed)

    X = _to_tensor(images_train)
    Xtr, ytr = X[idx_tr], torch.as_tensor(y_enc[idx_tr])
    Xval, yval = X[idx_val], y_enc[idx_val]

    net = timm.create_model("resnet50", pretrained=pretrained, num_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss()                     # unweighted: the batches are already balanced
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3)
    sampler = BalancedBatchSampler(y_enc[idx_tr], batch_size=batch_size, seed=seed)

    best_state, best_val, best_epoch, history = None, -1.0, -1, []
    for epoch in range(epochs):
        net.train()
        total, seen = 0.0, 0
        for b in sampler:
            b = torch.as_tensor(b)
            optimizer.zero_grad()
            loss = criterion(net(Xtr[b].to(device)), ytr[b].to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(b)
            seen += len(b)
        val_acc = balanced_accuracy_score(yval, _predict(net, Xval, device))
        scheduler.step(val_acc)                 # source validation drives the schedule, not target data
        history.append({"epoch": epoch, "train_loss": total / seen, "val_bal_acc": val_acc})
        if verbose:
            print(f"epoch {epoch:2d}  loss {total / seen:.4f}  source-val balanced acc {val_acc:.3f}")
        if val_acc > best_val:
            best_val, best_epoch, best_state = val_acc, epoch, copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    results = {}
    for name, (imgs, y) in eval_sets.items():
        proba = _predict_proba(net, _to_tensor(imgs), device)
        pred = proba.argmax(1)
        yt = le.transform(y)
        if len(np.unique(yt)) < 2:
            auc = float("nan")
        elif n_classes == 2:
            auc = roc_auc_score(yt, proba[:, 1])
        else:
            auc = roc_auc_score(yt, proba, multi_class="ovr", average="macro", labels=range(n_classes))
        results[name] = {
            "accuracy": accuracy_score(yt, pred),
            "balanced_accuracy": balanced_accuracy_score(yt, pred),
            "auc": auc,
            "confusion_matrix": confusion_matrix(yt, pred, labels=range(n_classes)),
            "class_counts": np.bincount(yt, minlength=n_classes),
        }
    return {"results": results, "classes": le.classes_, "best_epoch": best_epoch,
            "best_source_val_bal_acc": best_val, "history": history, "model": net}
