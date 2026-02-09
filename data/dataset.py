class ABIDE_dataset(Dataset):
    def __init__(self, root_dir):
        self.fmri_dir = os.path.join(root_dir, 'HOI_fmri_Z')
        self.msn_dir  = os.path.join(root_dir, 'HOI_MSN_Z')
        self.sfc_dir  = os.path.join(root_dir, 'HSFC_Z')
        self.classes  = ['ASD', 'TC']
        self.samples  = []

        for label, cls in enumerate(self.classes):
            cls_dir = os.path.join(self.fmri_dir, cls)
            if not os.path.exists(cls_dir):
                print(f"Warning: Directory {cls_dir} not found.")
                continue
            for fn in os.listdir(cls_dir):
                if fn.endswith('.npy'):
                    self.samples.append((fn, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fn, label = self.samples[idx]
        cls = self.classes[label]

        # fMRI: [1, D, H, W]
        fmri = torch.tensor(
            np.load(os.path.join(self.fmri_dir, cls, fn)),
            dtype=torch.float32
        ).unsqueeze(0)

        # MSN: [1, D, H, W]
        msn = torch.tensor(
            np.load(os.path.join(self.msn_dir, cls, fn)),
            dtype=torch.float32
        ).unsqueeze(0)

        # SFC: [1, 68]
        sfc_raw = np.load(os.path.join(self.sfc_dir, cls, fn))
        sfc = torch.tensor(sfc_raw, dtype=torch.float32)
        
        if sfc.numel() == 68:
            sfc = sfc.view(1, 68) 
        else:
            sfc = sfc.view(1, -1)

        return fmri, msn, sfc, label
    

class ADNI_dataset(Dataset):
    def __init__(self, root_dir):
        self.fmri_dir = os.path.join(root_dir, 'HOI_fmri_Z')
        self.msn_dir = os.path.join(root_dir, 'HOI_MSN_Z')
        self.sfc_dir = os.path.join(root_dir, 'HSFC_Z')
        self.classes = ['MCI', 'CN']
        self.samples = []
        for label_idx, cls in enumerate(self.classes):
            fmri_cls_dir = os.path.join(self.fmri_dir, cls)
            if not os.path.exists(fmri_cls_dir): continue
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