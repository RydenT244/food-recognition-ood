"""Michael's additional heads and same-checkpoint detector comparison.
Run: .venv/bin/python -u scripts/complete_experiments.py
Frozen embeddings are cached locally; no augmentation is used for the new heads.
"""
from pathlib import Path
import hashlib, json, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models, transforms
from datasets import load_dataset, load_dataset_builder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/additional_detectors'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / 'data/experiment_features'
CACHE.mkdir(parents=True, exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
CHECKPOINT = ROOT / 'models/food_cnn_8epochs.pth'
SHA = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
REVISION = '83488de741c1bd1ce27aa6a2b33e19c7bdf92ca9'
checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
KNOWN = checkpoint['known_classes']
DEV = ['pho', 'pad_thai']
OTHER = ['apple_pie', 'french_fries', 'caesar_salad']
TEST = ['bibimbap']
assert len(set(KNOWN + DEV + OTHER + TEST)) == len(KNOWN + DEV + OTHER + TEST)
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, len(KNOWN))
model.load_state_dict(checkpoint['model_state_dict'], strict=True)
model.to(DEVICE).eval()
transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
all_names = load_dataset_builder('ethz/food101', revision=REVISION).info.features['label'].names

def collect(split, quotas):
    key = hashlib.sha256(json.dumps([SHA, REVISION, split, quotas], sort_keys=True).encode()).hexdigest()[:16]
    path = CACHE / f'{key}.npz'
    if path.exists():
        print('Loading feature cache:', path.name, flush=True)
        with np.load(path) as z: return {k:z[k] for k in z.files}
    counts = dict.fromkeys(quotas, 0)
    features, labels, indices, batch = [], [], [], []
    def flush():
        if not batch: return
        with torch.inference_mode():
            x = torch.stack(batch).to(DEVICE)
            features.append(model.features(x).mean((2,3)).cpu().numpy())
        batch.clear()
    print('Collecting', split, quotas, flush=True)
    for idx, row in enumerate(load_dataset('ethz/food101', split=split, streaming=True, revision=REVISION)):
        name = all_names[row['label']]
        if name not in quotas or counts[name] >= quotas[name]: continue
        batch.append(transform(row['image'].convert('RGB')))
        labels.append(name); indices.append(idx); counts[name] += 1
        if len(batch)==32: flush()
        if len(labels)%100==0: print('Collected',len(labels), flush=True)
        if all(counts[k]==quotas[k] for k in quotas): break
    flush()
    assert counts == quotas, (counts, quotas)
    result = dict(x=np.concatenate(features), names=np.array(labels), indices=np.array(indices))
    np.savez_compressed(path, **result)
    return result

train = collect('train', {**dict.fromkeys(KNOWN,100), **dict.fromkeys(OTHER,100), **dict.fromkeys(DEV,50)})
validation = collect('validation', dict.fromkeys(KNOWN+TEST,250))
known_rows = np.flatnonzero(np.isin(train['names'], KNOWN))
y_all = np.array([KNOWN.index(n) for n in train['names'][known_rows]])
fit_local, hold_local = train_test_split(np.arange(len(known_rows)), test_size=.2, stratify=y_all, random_state=42)
fit = known_rows[fit_local]
y_fit = y_all[fit_local]
other_rows = np.flatnonzero(np.isin(train['names'], OTHER))
unknown_dev = np.flatnonzero(np.isin(train['names'], DEV))
known_dev, known_test = [], []
for name in KNOWN:
    rows = np.flatnonzero(validation['names']==name)
    known_dev.extend(rows[:20]); known_test.extend(rows[20:])
known_dev, known_test = np.array(known_dev), np.array(known_test)
unknown_test = np.flatnonzero(np.isin(validation['names'], TEST))
assert set(known_dev).isdisjoint(known_test)

# Manifest records source positions and roles, including unused internal validation.
manifest=[]
for split, dataset, roles in [
    ('train',train, [('known_training',fit),('unused_internal_validation',known_rows[hold_local]),
                     ('other_training',other_rows),('unknown_development',unknown_dev)]),
    ('validation',validation,[('known_development',known_dev),('known_test',known_test),('unknown_test',unknown_test)])]:
    for role, rows in roles:
        for i in rows: manifest.append(dict(split=split,source_index=int(dataset['indices'][i]),category=dataset['names'][i],role=role))
pd.DataFrame(manifest).to_csv(OUT/'split_manifest.csv', index=False)

history=[]
def train_head(kind):
    torch.manual_seed(SEED)
    head = nn.Sequential(nn.Dropout(.2), nn.Linear(1280, 5 if kind=='sigmoid' else 6))
    # Initialize fresh heads from the same seed, without using the baseline's trained head.
    ids = fit if kind=='sigmoid' else np.concatenate([fit,other_rows])
    labels = y_fit if kind=='sigmoid' else np.concatenate([y_fit,np.full(len(other_rows),5)])
    x=torch.tensor(train['x'][ids]); y=torch.tensor(labels, dtype=torch.long)
    target = torch.nn.functional.one_hot(y,5).float() if kind=='sigmoid' else y
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,target),batch_size=16,shuffle=True,
                                      generator=torch.Generator().manual_seed(SEED))
    loss_fn=nn.BCEWithLogitsLoss() if kind=='sigmoid' else nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(head.parameters(),lr=.001)
    for epoch in range(1,9):
        head.train(); total=0
        for xb,yb in loader:
            optimizer.zero_grad(); loss=loss_fn(head(xb),yb); loss.backward(); optimizer.step()
            total+=loss.item()*len(xb)
        history.append(dict(method=kind,epoch=epoch,training_loss=total/len(x)))
        print(kind, 'epoch',epoch,'loss',round(total/len(x),4),flush=True)
    head.eval()
    torch.save(dict(head_state_dict=head.state_dict(),known_classes=KNOWN,other_classes=OTHER if kind=='other' else [],
                    epoch=8,seed=SEED,backbone_checkpoint_sha256=SHA),ROOT/f'models/{kind}_head.pth')
    return head
sigmoid=train_head('sigmoid'); other=train_head('other')
pd.DataFrame(history).to_csv(OUT/'training_history.csv',index=False)
# Prototypes match Ryden's reference protocol: all 100 training-split examples/class.
prototypes=np.stack([train['x'][train['names']==name].mean(0) for name in KNOWN])

def outputs(x):
    with torch.inference_mode():
        soft=model.classifier(torch.tensor(x).to(DEVICE)).softmax(1).cpu().numpy()
        sig=sigmoid(torch.tensor(x)).sigmoid().numpy()
        six=other(torch.tensor(x)).softmax(1).numpy()
    euclid=np.linalg.norm(x[:,None,:]-prototypes[None,:,:],axis=2).min(1)
    cosine=(1-(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)) @
            (prototypes/np.maximum(np.linalg.norm(prototypes,axis=1,keepdims=True),1e-12)).T).min(1)
    return {'softmax':(1-soft.max(1),soft.argmax(1)), 'euclidean':(euclid,soft.argmax(1)),
            'cosine':(cosine,soft.argmax(1)), 'sigmoid':(1-sig.max(1),sig.argmax(1)),
            'other':(six[:,5],six[:,:5].argmax(1))}, six.argmax(1)

# Choose every operating threshold before examining any final-test scores.
dk,_=outputs(validation['x'][known_dev]); du,_=outputs(train['x'][unknown_dev])
thresholds={}; sweeps=[]
for method in dk:
    a,b=dk[method][0],du[method][0]
    candidates=np.r_[-np.inf,np.unique(np.r_[a,b]),np.inf]
    options=[]
    for t in candidates:
        frr=float((a>t).mean()); recall=float((b>t).mean())
        sweeps.append(dict(method=method,threshold=t,known_false_rejection=frr,unknown_recall=recall))
        if frr<=.10: options.append((recall,-frr,float(t)))
    thresholds[method]=max(options)[2]
pd.DataFrame(sweeps).to_csv(OUT/'development_thresholds.csv',index=False)
(OUT/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
tk,six_known=outputs(validation['x'][known_test]); tu,six_unknown=outputs(validation['x'][unknown_test])
true=np.array([KNOWN.index(n) for n in validation['names'][known_test]])
summary=[]; predictions=[]
fig,ax=plt.subplots(figsize=(7,6))
for method in tk:
    a,pred=tk[method]; b,_=tu[method]; t=thresholds[method]
    accept=a<=t
    scores=np.r_[a,b]; binary=np.r_[np.zeros(len(a)),np.ones(len(b))]
    auc=roc_auc_score(binary,scores)
    summary.append(dict(method=method,threshold=t,development_auroc=roc_auc_score(
        np.r_[np.zeros(len(dk[method][0])),np.ones(len(du[method][0]))],np.r_[dk[method][0],du[method][0]]),
        test_auroc=auc,known_accuracy_before_rejection=float((pred==true).mean()),
        unknown_recall=float((b>t).mean()),known_false_rejection=float((~accept).mean()),
        accepted_known_accuracy=float((pred[accept]==true[accept]).mean()) if accept.any() else None,
        correct_and_accepted_known_rate=float(((pred==true)&accept).mean())))
    fpr,tpr,_=roc_curve(binary,scores); ax.plot(fpr,tpr,label=f'{method}: {auc:.3f}')
    for role, rows, vals, preds in [('known_test',known_test,a,pred),('unknown_test',unknown_test,b,tu[method][1])]:
        for i,s,p in zip(rows,vals,preds): predictions.append(dict(method=method,role=role,
            source_index=int(validation['indices'][i]),category=validation['names'][i],score=float(s),
            predicted_known_class=KNOWN[p],rejected=bool(s>t)))
    pd.DataFrame(classification_report(true,pred,labels=list(range(5)),target_names=KNOWN,
                                      output_dict=True,zero_division=0)).T.to_csv(OUT/f'{method}_classification.csv')
    pd.DataFrame(confusion_matrix(true,pred,labels=list(range(5))),index=KNOWN,columns=KNOWN).to_csv(OUT/f'{method}_confusion.csv')
ax.plot([0,1],[0,1],'k--'); ax.set(xlabel='Known false rejection rate',ylabel='Unknown detection rate',title='Final test: held-out known images and bibimbap')
ax.legend(); fig.tight_layout(); fig.savefig(OUT/'test_roc.png',dpi=160); plt.close(fig)
pd.DataFrame(summary).to_csv(OUT/'comparison.csv',index=False)
pd.DataFrame(predictions).to_csv(OUT/'test_predictions.csv',index=False)
# Natural six-way argmax rule is also reported, separate from calibrated other-probability rule.
argmax=dict(known_accuracy=float((six_known==true).mean()),known_false_rejection=float((six_known==5).mean()),
            unknown_recall=float((six_unknown==5).mean()))
metadata=dict(seed=SEED,epochs=8,revision=REVISION,checkpoint_sha256=SHA,known_classes=KNOWN,
              unknown_development_classes=DEV,other_training_classes=OTHER,unknown_test_classes=TEST,
              known_test_images=len(known_test),unknown_test_images=len(unknown_test),
              threshold_rule='maximize development unknown recall subject to known false rejection <= 10%; ties minimize false rejection then maximize threshold',
              six_way_argmax=argmax,torch_version=str(torch.__version__),
              limitations=['One final unknown category','Other head receives 300 additional labeled images',
                           'New heads use cached deterministic embeddings without horizontal-flip augmentation',
                           'Baseline is Michael fresh checkpoint, not Ryden original weights'])
(OUT/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(pd.DataFrame(summary).to_string(index=False),flush=True)
