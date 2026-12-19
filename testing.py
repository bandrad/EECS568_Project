import glob
import os
import torch
from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.trainer import Trainer
from baseline_synthetic_mimic3_rnn import RegularizedOntologyRETAIN, TASKS, SPLIT_SEED

# 1. Load exact same cohort and test split (seed=42)
base = MIMIC3Dataset(
    root="./data/synthetic_mimic3",
    tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
    refresh_cache=False,
)
sd = base.set_task(TASKS["mortality"])
_, _, test_ds = split_by_patient(sd, [0.8, 0.1, 0.1], seed=SPLIT_SEED)
test_dl = get_dataloader(test_ds, batch_size=64, shuffle=False)

# 2. Load your trained RegularizedOntologyRETAIN checkpoint
ont_keys = ["conditions", "procedures", "drugs", "cond_parents", "proc_parents", "drug_parents"]
matches = sorted(
    glob.glob("./output/mortality_retain*/*.ckpt") + glob.glob("./output/mortality_retain*/*/*.ckpt"),
    key=os.path.getmtime,
)
assert matches, "No RETAIN checkpoint found. Run `find ./output -type f` to check filename."
print(f"Loaded checkpoint: {matches[-1]}")

retain_model = RegularizedOntologyRETAIN(
    dataset=sd, feature_keys=ont_keys, label_key="label", mode="binary",
    embedding_dim=64, dropout=0.5, code_dropout=0.0
)
retain_model.load_state_dict(torch.load(matches[-1], map_location="cpu"))
retain_model.eval()

# Helper dataloader wrapper that drops codes on the fly during evaluation
class NoisyDataLoader:
    def __init__(self, base_dl, keys, drop_rate, seed=42):
        self.base_dl = base_dl
        self.keys = keys
        self.drop_rate = drop_rate
        self.seed = seed

    def __len__(self):
        return len(self.base_dl)

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed)
        for batch in self.base_dl:
            if self.drop_rate == 0.0:
                yield batch
                continue
            noisy_batch = dict(batch)
            for k in self.keys:
                new_col = []
                for visits in batch[k]:
                    codes = visits[0]
                    kept = [c for c in codes if torch.rand(1, generator=gen).item() > self.drop_rate]
                    new_col.append([kept if kept else [codes[0]]])
                noisy_batch[k] = new_col
            yield noisy_batch

# ==============================================================================
# PART 1: SPARSITY / MISSINGNESS STRESS TEST
# ==============================================================================
print("\n=== 1. SPARSITY STRESS TEST (Test Set Code Dropout) ===")
ret_trainer = Trainer(model=retain_model, metrics=["roc_auc", "pr_auc"])
for drop_rate in [0.0, 0.1, 0.2, 0.4]:
    m_ret = ret_trainer.evaluate(NoisyDataLoader(test_dl, ont_keys, drop_rate, seed=42))
    print(f"Drop {int(drop_rate*100):2d}% -> RETAIN AUPRC: {m_ret['pr_auc']:.4f} | AUROC: {m_ret['roc_auc']:.4f}")

# ==============================================================================
# PART 2: INTERPRETABILITY (Leave-One-Code-Out Feature Attribution)
# ==============================================================================
print("\n=== 2. INTERPRETABILITY: TOP RISK-DRIVING CODES (TRUE POSITIVE CASE) ===")
sample_list = [sd.samples[i] for i in test_ds.indices]

scored_samples = []
with torch.no_grad():
    for s in sample_list:
        inp = {k: [s[k]] for k in ont_keys + ["label"]}
        prob = retain_model(**inp)["y_prob"].item()
        scored_samples.append((prob, s))

scored_samples.sort(key=lambda x: x[0], reverse=True)
top_tp_prob, top_tp = next((p, s) for p, s in scored_samples if s["label"] == 1)

impacts = []
with torch.no_grad():
    for mod in ["conditions", "procedures", "drugs"]:
        for code in set(top_tp[mod][0]):
            ablated = {k: [top_tp[k]] for k in ont_keys + ["label"]}
            ablated[mod] = [[[c for c in top_tp[mod][0] if c != code] or ["<unk>"]]]
            new_prob = retain_model(**ablated)["y_prob"].item()
            impacts.append((top_tp_prob - new_prob, mod, code))

impacts.sort(reverse=True)
print(f"Visit {top_tp['visit_id']} (True Label=1) | Predicted Mortality Risk: {top_tp_prob:.4f}")
for delta, mod, code in impacts[:5]:
    print(f"  - [{mod}] {code}: +{delta:.4f} risk contribution")

# ==============================================================================
# PART 3: ERROR CASE STUDIES & AUDITING (False Positive vs. False Negative)
# ==============================================================================
print("\n=== 3. ERROR ANALYSIS & AUDITING ===")
fp_prob, fp_sample = next((p, s) for p, s in scored_samples if s["label"] == 0)
fn_prob, fn_sample = next((p, s) for p, s in reversed(scored_samples) if s["label"] == 1)

print(f"\n[False Positive] Visit {fp_sample['visit_id']} | True=0, Pred={fp_prob:.4f}")
print(f"  Diagnoses ({len(fp_sample['conditions'][0])}): {fp_sample['conditions'][0][:6]}")
print(f"  Procedures ({len(fp_sample['procedures'][0])}): {fp_sample['procedures'][0][:6]}")
print(f"  Drugs ({len(fp_sample['drugs'][0])}): {fp_sample['drugs'][0][:6]}")

print(f"\n[False Negative] Visit {fn_sample['visit_id']} | True=1, Pred={fn_prob:.4f}")
print(f"  Diagnoses ({len(fn_sample['conditions'][0])}): {fn_sample['conditions'][0][:6]}")
print(f"  Procedures ({len(fn_sample['procedures'][0])}): {fn_sample['procedures'][0][:6]}")
print(f"  Drugs ({len(fn_sample['drugs'][0])}): {fn_sample['drugs'][0][:6]}")