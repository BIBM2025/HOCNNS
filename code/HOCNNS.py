import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torch.optim import Adam


# ------------- Dataset -------------

class ADCDataset(Dataset):
    def __init__(self, root_dir):
        self.fmri_dir = os.path.join(root_dir, 'HOI_fmri')
        self.msn_dir = os.path.join(root_dir, 'HOI_MSN')
        self.sfc_dir = os.path.join(root_dir, 'SFC_npy')
        self.classes = ['CN', 'MCI']
        self.samples = []
        for label_idx, cls in enumerate(self.classes):
            fmri_cls_dir = os.path.join(self.fmri_dir, cls)
            for fn in os.listdir(fmri_cls_dir):
                if fn.endswith('.npy'):
                    self.samples.append((fn, label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fn, label = self.samples[idx]
        fmri_path = os.path.join(self.fmri_dir, self.classes[label], fn)
        msn_path = os.path.join(self.msn_dir, self.classes[label], fn)
        sfc_path = os.path.join(self.sfc_dir, self.classes[label], fn)
        fmri = np.load(fmri_path).astype(np.float32)
        msn = np.load(msn_path).astype(np.float32)
        sfc = np.load(sfc_path).astype(np.float32)
        fmri = torch.tensor(fmri).unsqueeze(0)  # [1,68,68,68]
        msn = torch.tensor(msn).unsqueeze(0)    # [1,68,68,68]
        sfc = torch.tensor(sfc).squeeze(-1).unsqueeze(0)  # [1,68]
        return fmri, msn, sfc, label


# ------------- Model -------------

class Feature3DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8 * 8, 128),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc(x)
        return x


class Feature1DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 17, 64),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc(x)
        return x


class MultiInputCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fmri_branch = Feature3DCNN()
        self.msn_branch = Feature3DCNN()
        self.sfc_branch = Feature1DCNN()
        self.classifier = nn.Sequential(
            nn.Linear(320, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, fmri, msn, sfc):
        f_feat = self.fmri_branch(fmri)
        m_feat = self.msn_branch(msn)
        s_feat = self.sfc_branch(sfc)
        x = torch.cat([f_feat, m_feat, s_feat], dim=1)
        out = self.classifier(x)
        return out, x


# ------------- Training and Feature Extraction -------------

def train_model(model, train_loader, val_loader, device, epochs=20, patience=5):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)

    best_loss = float('inf')
    best_model_wts = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for fmri, msn, sfc, labels in train_loader:
            fmri, msn, sfc, labels = fmri.to(device), msn.to(device), sfc.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs, _ = model(fmri, msn, sfc)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for fmri, msn, sfc, labels in val_loader:
                fmri, msn, sfc, labels = fmri.to(device), msn.to(device), sfc.to(device), labels.to(device)
                outputs, _ = model(fmri, msn, sfc)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
        val_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch + 1} epochs.")
                break

    if best_model_wts is not None:
        model.load_state_dict(best_model_wts)


def extract_features(model, dataloader, device):
    model.to(device)
    model.eval()
    features = []
    labels_all = []
    with torch.no_grad():
        for fmri, msn, sfc, labels in dataloader:
            fmri, msn, sfc = fmri.to(device), msn.to(device), sfc.to(device)
            _, feat = model(fmri, msn, sfc)
            features.append(feat.cpu().numpy())
            labels_all.append(labels.numpy())
    features = np.concatenate(features, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)
    return features, labels_all


# ------------- Main -------------

def main():

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    root_dir = '/data/'
    dataset = ADCDataset(root_dir)

    all_labels = [label for _, label in dataset.samples]
    all_indices = np.arange(len(dataset))

    # Step 1: Split out an independent test set (15%)
    train_idx, test_idx = train_test_split(
        all_indices, test_size=0.15, stratify=all_labels, random_state=42)

    train_dataset = Subset(dataset, train_idx)
    test_dataset = Subset(dataset, test_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 2: Use StratifiedKFold on train_dataset for hyperparameter tuning / model selection
    train_labels = [dataset.samples[i][1] for i in train_idx]
    train_indices = np.arange(len(train_dataset))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold = 1
    accs, f1s, aucs = [], [], []
    cms = []

    print("Starting 5-fold cross-validation on training set...")
    for tr_idx, val_idx in skf.split(train_indices, train_labels):
        print(f"\n===== Fold {fold} (CV on train set) =====")
        sub_train = Subset(train_dataset, tr_idx)
        sub_val = Subset(train_dataset, val_idx)

        train_loader = DataLoader(sub_train, batch_size=8, shuffle=True, num_workers=2)
        val_loader = DataLoader(sub_val, batch_size=8, shuffle=False, num_workers=2)

        model = MultiInputCNN()

        train_model(model, train_loader, val_loader, device, epochs=40, patience=15)

        # Extract features for SVM
        train_feats, train_lbls = extract_features(model, train_loader, device)
        val_feats, val_lbls = extract_features(model, val_loader, device)

        # PCA
        pca = PCA(n_components=60)
        train_pca = pca.fit_transform(train_feats)
        val_pca = pca.transform(val_feats)

        svm = SVC(kernel='linear', C=1.0, probability=True)
        #svm = SVC(kernel='rbf', gamma='scale', C=1.0, probability=True)
        svm.fit(train_pca, train_lbls)

        val_pred = svm.predict(val_pca)
        val_probs = svm.predict_proba(val_pca)[:, 1]

        acc = accuracy_score(val_lbls, val_pred)
        f1 = f1_score(val_lbls, val_pred)
        auc = roc_auc_score(val_lbls, val_probs)
        cm = confusion_matrix(val_lbls, val_pred)

        print(f"Fold {fold} Validation Accuracy: {acc:.4f}")
        print(f"Fold {fold} Validation F1-score: {f1:.4f}")
        print(f"Fold {fold} Validation AUC: {auc:.4f}")
        print(f"Fold {fold} Validation Confusion Matrix:\n{cm}")

        accs.append(acc)
        f1s.append(f1)
        aucs.append(auc)
        cms.append(cm)

        fold += 1

    print("\n===== CV results on training set =====")
    print(f"Mean Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"Mean F1-score: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"Mean AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"Summed Confusion Matrix over folds:\n{np.sum(cms, axis=0)}")

    # Step 3: Train final model on full training data (train_dataset)
    print("\nTraining final model on full training set...")
    # For early stopping, split small val from train_dataset again or just train fully without val
    # Here we train without early stopping for simplicity
    train_loader_full = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    final_model = MultiInputCNN()
    # Train without early stopping (just epochs)
    train_model(final_model, train_loader_full, train_loader_full, device, epochs=35, patience=1000)  # effectively no early stop

    # Extract features for final SVM training
    train_features_full, train_labels_full = extract_features(final_model, train_loader_full, device)

    # PCA fit on full train features
    pca_final = PCA(n_components=50)
    train_pca_full = pca_final.fit_transform(train_features_full)

    # Train final SVM
    final_svm = SVC(kernel='linear', C=1.0, probability=True)
    final_svm.fit(train_pca_full, train_labels_full)

    # Step 4: Evaluate on independent test set
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2)
    test_features, test_labels = extract_features(final_model, test_loader, device)
    test_pca = pca_final.transform(test_features)

    test_pred = final_svm.predict(test_pca)
    test_probs = final_svm.predict_proba(test_pca)[:, 1]

    test_acc = accuracy_score(test_labels, test_pred)
    test_f1 = f1_score(test_labels, test_pred)
    test_auc = roc_auc_score(test_labels, test_probs)
    test_cm = confusion_matrix(test_labels, test_pred)

    print("\n===== Final model evaluation on independent test set =====")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1-score: {test_f1:.4f}")
    print(f"Test AUC: {test_auc:.4f}")
    print(f"Test Confusion Matrix:\n{test_cm}")


if __name__ == '__main__':
    main()