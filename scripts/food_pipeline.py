"""Inference-only interface for the five evaluated food-rejection methods."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

METHODS = ('softmax', 'euclidean', 'cosine', 'sigmoid', 'other')

class FoodPipeline:
    def __init__(self, root=None, device=None):
        self.root = Path(root) if root else Path(__file__).resolve().parents[1]
        self.device = torch.device(device or ('mps' if torch.backends.mps.is_available() else
                                             'cuda' if torch.cuda.is_available() else 'cpu'))
        result_dir = self.root / 'results/additional_detectors'
        self.metadata = json.loads((result_dir / 'run.json').read_text())
        self.thresholds = json.loads((result_dir / 'thresholds.json').read_text())
        self.classes = self.metadata['known_classes']
        path = self.root / 'models/food_cnn_8epochs.pth'
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}. Obtain the exact evaluated checkpoint; see results/additional_detectors/run.json.')
        self.backbone_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.backbone_sha != self.metadata['checkpoint_sha256']:
            raise ValueError('Baseline checkpoint differs from the evaluated model. Its thresholds must not be reused.')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['known_classes'] != self.classes:
            raise ValueError('Baseline class order does not match evaluation metadata.')
        self.model = models.mobilenet_v2(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.last_channel, len(self.classes))
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.model.to(self.device).eval()
        self.heads = {}
        for method, outputs in [('sigmoid',5), ('other',6)]:
            path = self.root / f'models/{method}_head.pth'
            if not path.exists():
                raise FileNotFoundError(f'Missing {path}. Obtain the evaluated head checkpoint or run Notebook 4.')
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['backbone_checkpoint_sha256'] != self.backbone_sha or saved['known_classes'] != self.classes:
                raise ValueError(f'{method} head is incompatible with the evaluated backbone.')
            head = nn.Sequential(nn.Dropout(.2), nn.Linear(1280, outputs))
            head.load_state_dict(saved['head_state_dict'], strict=True)
            self.heads[method] = head.to(self.device).eval()
        self.prototypes = self._load_prototypes()
        if set(self.thresholds) != set(METHODS) or not all(np.isfinite(v) for v in self.thresholds.values()):
            raise ValueError('Missing or invalid saved detector thresholds.')
        self.transform = transforms.Compose([
            transforms.Resize((224,224)), transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def _load_prototypes(self):
        # Reconstruct exactly the reference means used in Notebook 4, without retraining.
        quotas = {**dict.fromkeys(self.classes,100),
                  **dict.fromkeys(self.metadata['other_training_classes'],100),
                  **dict.fromkeys(self.metadata['unknown_development_classes'],50)}
        key = hashlib.sha256(json.dumps([self.backbone_sha,self.metadata['revision'],'train',quotas],
                                       sort_keys=True).encode()).hexdigest()[:16]
        cache = self.root / f'data/experiment_features/{key}.npz'
        exported = self.root / 'models/food_prototypes.npz'
        if cache.exists():
            with np.load(cache, allow_pickle=False) as data:
                for name in self.classes:
                    if (data['names']==name).sum()!=100:
                        raise ValueError('Reference cache must contain 100 images per known class.')
                prototypes = np.stack([data['x'][data['names']==name].mean(0) for name in self.classes])
            np.savez_compressed(exported, prototypes=prototypes, known_classes=self.classes,
                                backbone_sha=self.backbone_sha, revision=self.metadata['revision'])
        elif exported.exists():
            with np.load(exported, allow_pickle=False) as data:
                if (str(data['backbone_sha']) != self.backbone_sha or
                    list(data['known_classes']) != self.classes or
                    str(data['revision']) != self.metadata['revision']):
                    raise ValueError('Prototype provenance does not match the evaluated model.')
                prototypes = data['prototypes'].copy()
        else:
            raise FileNotFoundError('Missing reference embeddings. Obtain models/food_prototypes.npz from the evaluated run, or run Notebook 4 to create its feature cache.')
        if prototypes.shape != (5,1280) or not np.isfinite(prototypes).all():
            raise ValueError('Invalid prototype matrix.')
        return prototypes

    @torch.inference_mode()
    def predict_features(self, features):
        """Return method results for a batch of embeddings; also used for parity checks."""
        x = np.asarray(features, dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=1280 or not np.isfinite(x).all():
            raise ValueError('Expected finite embeddings with shape (N, 1280).')
        tensor = torch.as_tensor(x,device=self.device)
        soft = self.model.classifier(tensor).softmax(1).cpu().numpy()
        sig = self.heads['sigmoid'](tensor).sigmoid().cpu().numpy()
        other = self.heads['other'](tensor).softmax(1).cpu().numpy()
        euclidean = np.linalg.norm(x[:,None,:]-self.prototypes[None,:,:],axis=2).min(1)
        cosine = (1-(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)) @
                  (self.prototypes/np.maximum(np.linalg.norm(self.prototypes,axis=1,keepdims=True),1e-12)).T).min(1)
        values = {'softmax': (1-soft.max(1),soft.argmax(1)),
                  'euclidean': (euclidean,soft.argmax(1)), 'cosine': (cosine,soft.argmax(1)),
                  'sigmoid': (1-sig.max(1),sig.argmax(1)),
                  'other': (other[:,5],other[:,:5].argmax(1))}
        results=[]
        for i in range(len(x)):
            row={}
            for method,(scores,labels) in values.items():
                score=float(scores[i]); threshold=self.thresholds[method]
                rejected=score>threshold
                candidate=self.classes[int(labels[i])]
                row[method]=dict(method=method,label='Unknown food' if rejected else candidate,
                                 candidate_label=candidate,rejected=rejected,unknown_score=score,
                                 threshold=threshold)
            results.append(row)
        return results

    @torch.inference_mode()
    def predict_image(self, image, method='softmax'):
        """Accept a PIL image or path. method='all' returns the five decisions."""
        if method not in (*METHODS,'all','ensemble'):
            raise ValueError(f'Method must be one of {METHODS} or all.')
        if isinstance(image,(str,Path)):
            with Image.open(image) as source: image=source.convert('RGB')
        if not isinstance(image,Image.Image):
            raise TypeError('Provide a PIL image or image file path.')
        x=self.transform(image.convert('RGB')).unsqueeze(0).to(self.device)
        features=self.model.features(x).mean((2,3)).cpu().numpy()
        result=self.predict_features(features)[0]
        if method == 'ensemble':
            return self.majority_vote(result)
        return result if method=='all' else result[method]

    @staticmethod
    def majority_vote(decisions):
        """Five fixed binary votes; accepted labels come from the baseline CNN."""
        if set(decisions) != set(METHODS):
            raise ValueError('All five methods are required; no partial voting.')
        votes = sum(bool(decisions[m]['rejected']) for m in METHODS)
        rejected = votes >= 3
        candidate = decisions['softmax']['candidate_label']
        return dict(label='Unknown food' if rejected else candidate,
                    candidate_label=candidate, rejected=rejected,
                    unknown_votes=votes, known_votes=5-votes,
                    rule='Reject with at least 3 of 5 votes; accepted food label uses baseline softmax.')
