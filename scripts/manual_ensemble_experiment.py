"""Predeclared ten-image exploratory experiment; no threshold tuning."""
from pathlib import Path
import sys,json
import pandas as pd
from datasets import load_dataset,load_dataset_builder
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.food_pipeline import FoodPipeline
p=FoodPipeline(ROOT)
unknown=['dumplings','spaghetti_bolognese','waffles','edamame','lobster_bisque']
excluded=set(p.classes+p.metadata['unknown_development_classes']+p.metadata['other_training_classes']+p.metadata['unknown_test_classes']+['ice_cream','chocolate_cake','macarons'])
assert not excluded.intersection(unknown)
revision=p.metadata['revision']
out=ROOT/'results/manual_ensemble';out.mkdir(exist_ok=True,parents=True)
imgs=ROOT/'data/manual_ensemble';imgs.mkdir(exist_ok=True,parents=True)
# Freeze selection before looking at any predictions. Known images: 101st per
# class in train, beyond the first 100 used for training/reference embeddings.
plan=dict(known=p.classes,unknown=unknown,split='train',revision=revision,
          selection='101st train image per known class; first train image per unknown class',
          rule='unknown if >=3/5 reject; known label from baseline; no tuning')
(out/'protocol.json').write_text(json.dumps(plan,indent=2))
counts=dict.fromkeys(p.classes+unknown,0);selected={}
selection_cache=imgs/'selection.json'
if selection_cache.exists():
    selected={name:(item['source_index'],imgs/f'{name}.png') for name,item in json.loads(selection_cache.read_text()).items()}
else:
    names=load_dataset_builder('ethz/food101',revision=revision).info.features['label'].names
    for idx,row in enumerate(load_dataset('ethz/food101',split='train',streaming=True,revision=revision)):
     name=names[row['label']]
     if name not in counts or name in selected:continue
     counts[name]+=1
     target=101 if name in p.classes else 1
     if counts[name]!=target:continue
     image=row['image'].convert('RGB');path=imgs/f'{name}.png';image.save(path)
     selected[name]=(idx,path)
     print('Selected',name,idx,flush=True)
     if len(selected)==10:break
    selection_cache.write_text(json.dumps({name:{'source_index':idx} for name,(idx,path) in selected.items()},indent=2))
assert len(selected)==10
rows=[];manifest=[];sheet=Image.new('RGB',(1000,750),'white');draw=ImageDraw.Draw(sheet)
for j,name in enumerate(p.classes+unknown):
 idx,path=selected[name];image=Image.open(path);dec=p.predict_image(image,'all');ensemble=p.majority_vote(dec)
 manifest.append(dict(category=name,source_index=idx,split='train',revision=revision,path=str(path.relative_to(ROOT))))
 actual_unknown=name in unknown
 for method,r in {**dec,'ensemble':ensemble}.items():
  rows.append(dict(category=name,actual_unknown=actual_unknown,**{**r,"method":method},
                   detection_correct=r['rejected']==actual_unknown,
                   final_correct=r['rejected'] if actual_unknown else r['label']==name))
 image.thumbnail((195,300));x=(j%5)*200;y=(j//5)*375;sheet.paste(image,(x,y+45))
 draw.text((x+3,y+3),name,fill='black');draw.text((x+3,y+20),ensemble['label'],fill='black')
pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False)
pd.DataFrame(manifest).to_csv(out/'image_manifest.csv',index=False)
sheet.save(out/'examples.png')
d=pd.DataFrame(rows);summary=[]
for m,g in d.groupby('method'):
 k=g[~g.actual_unknown];u=g[g.actual_unknown]
 summary.append(dict(method=m,known_correct=int(k.final_correct.sum()),known_rejected=int(k.rejected.sum()),unknown_detected=int(u.rejected.sum())))
pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
