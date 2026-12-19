"""给完整 Grad-CAM 图集补充全部 10000 张 LayerCAM，并更新方法切换索引。"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from build_gradcam_atlas import BG, INK, LAYERS, MUTED, TEAL, ZH, font, probability_text, render_panel, visual_components
from config import MODEL_DIR, TrainConfig
from data import load_cifar10
from evaluate import build_model_from_checkpoint
from gradcam import LayerCAM
from utils import choose_device, save_json, set_reproducibility


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=MODEL_DIR/'gradcam_atlas')
    parser.add_argument("--checkpoint",type=Path,help="可选；图集迁移后覆盖 manifest 中原权重路径")
    parser.add_argument("--data-dir",type=Path,help="可选；覆盖图集保存的数据集路径")
    args=parser.parse_args()
    output=args.output_dir.resolve()
    started=time.perf_counter()
    source=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    checkpoint_path=args.checkpoint or Path(source['source_checkpoint'])
    # 追加的方法必须解释同一组权重，不能混用不同训练结果。
    with checkpoint_path.open('rb') as file:
        if hashlib.file_digest(file,'sha256').hexdigest()!=source['checkpoint_sha256']:
            raise ValueError('checkpoint 与原 Grad-CAM 图集的权重散列不一致')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    set_reproducibility(checkpoint['config']['seed'])
    device=choose_device('auto')
    model=build_model_from_checkpoint(checkpoint).to(device).eval().requires_grad_(False)
    data_dir=args.data_dir or Path(source.get('data_dir',str(TrainConfig().data_dir)))
    dataset=load_cifar10(data_dir,'test')
    text=(output/'atlas_data.js').read_text(encoding='utf-8')
    payload=json.loads(text.removeprefix('window.ATLAS_DATA=').strip().removesuffix(';'))
    layer_root=output/'layercam'
    layer_root.mkdir(exist_ok=False)
    count=len(dataset)
    maps=[np.empty((count,32,32),np.float32) for _ in LAYERS]
    raw=[np.empty((count,size,size),np.float32) for size in [4,8]]
    true_maps=[np.zeros((count,32,32),np.float32) for _ in LAYERS]
    true_raw=[np.zeros((count,size,size),np.float32) for size in [4,8]]
    positive=np.empty((count,2),bool)
    true_positive=np.zeros((count,2),bool)
    probabilities=np.empty((count,10),np.float32)
    batch_error=0.
    with LayerCAM(model,LAYERS) as cam:
        for start in range(0,count,64):
            stop=min(start+64,count)
            images=torch.stack([dataset[i][0] for i in range(start,stop)]).to(device)
            result=cam.compute(images)
            probabilities[start:stop]=result['logits'].softmax(1).numpy()
            if start==0:
                single=cam.compute(images[:1])
                for name in LAYERS:
                    delta=float((single['maps_32'][name][0]-result['maps_32'][name][0]).abs().max())
                    batch_error=max(batch_error,delta)
                    torch.testing.assert_close(single['maps_32'][name][0],result['maps_32'][name][0],rtol=2e-4,atol=2e-5)
            for j,name in enumerate(LAYERS):
                maps[j][start:stop]=result['maps_32'][name].numpy()
                raw[j][start:stop]=result['raw_maps'][name].numpy()
                positive[start:stop,j]=result['positive'][name].numpy()
            wrong=np.flatnonzero(result['targets'].numpy()!=dataset.labels[start:stop])
            if len(wrong):
                true_result=cam.compute(images[wrong],torch.tensor(dataset.labels[start:stop][wrong],device=device))
                for j,name in enumerate(LAYERS):
                    true_maps[j][start+wrong]=true_result['maps_32'][name].numpy()
                    true_raw[j][start+wrong]=true_result['raw_maps'][name].numpy()
                    true_positive[start+wrong,j]=true_result['positive'][name].numpy()
            if start%640==0 or stop==count:
                print('LayerCAM:',stop,'/',count,flush=True)
    predicted=probabilities.argmax(1)
    assert all(int(pred)==item['prediction'] for pred,item in zip(predicted,payload['items']))
    assert all(torch.equal(value.cpu(),checkpoint['model_state_dict'][name]) for name,value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())
    errors=np.flatnonzero(predicted!=dataset.labels)
    np.savez_compressed(output/'raw_layercam.npz',predicted_target_cam_4x4=raw[0],predicted_target_cam_8x8=raw[1],
                        predicted_target_positive=positive,error_indices=errors,true_target_cam_4x4=true_raw[0][errors],
                        true_target_cam_8x8=true_raw[1][errors],true_target_positive=true_positive[errors],
                        labels=dataset.labels,predictions=predicted,probabilities=probabilities)
    for index,item in enumerate(payload['items']):
        label,prediction=item['label'],item['prediction']
        sub=dataset.class_names[label]
        relative=f'layercam/images/{sub}/test_{index:05d}.png'
        parts=render_panel(dataset.images[index].transpose(1,2,0),[m[index] for m in maps],positive[index],index,
                           label,prediction,prediction,float(probabilities[index,prediction]),output/relative,method='LayerCAM')
        thumbnail=f'layercam/thumbnails/{sub}/test_{index:05d}.jpg'
        path=output/thumbnail
        path.parent.mkdir(parents=True,exist_ok=True)
        strip=Image.new('RGB',(384,128))
        for j,k in enumerate([0,2,4]):
            strip.paste(parts[k].resize((128,128),Image.Resampling.NEAREST),(j*128,0))
        strip.save(path,quality=91)
        alternative=''
        if label!=prediction:
            alternative=f'layercam/errors_true_target/{sub}/test_{index:05d}.png'
            render_panel(dataset.images[index].transpose(1,2,0),[m[index] for m in true_maps],true_positive[index],index,
                         label,prediction,label,float(probabilities[index,label]),output/alternative,method='LayerCAM')
        item.update(layercam_image=relative,layercam_thumbnail=thumbnail,layercam_alternative=alternative,
                    layercam_positive4=bool(positive[index,0]),layercam_positive8=bool(positive[index,1]))
        if (index+1)%1000==0:
            print('Rendered LayerCAM:',index+1,'/10000',flush=True)
    shortlist=[]
    for label,sub in enumerate(dataset.class_names):
        candidates=np.flatnonzero((dataset.labels==label)&(predicted==label)&positive.all(1))
        candidates=candidates[np.argsort(probabilities[candidates,label])]
        ranks=np.rint(np.linspace(.35,.97,12)*(len(candidates)-1)).astype(int)
        for index in np.unique(candidates[ranks]):
            shortlist.append(int(index))
            render_panel(dataset.images[index].transpose(1,2,0),[m[index] for m in maps],positive[index],int(index),
                         label,label,label,float(probabilities[index,label]),
                         layer_root/'report_candidates'/sub/f'test_{index:05d}.png',large=True,method='LayerCAM')
    contacts=[]
    for label,sub in enumerate(dataset.class_names):
        indices=np.flatnonzero(dataset.labels==label)
        for page,start in enumerate(range(0,1000,100),1):
            sheet=Image.new('RGB',(2100,1800),BG)
            draw=ImageDraw.Draw(sheet)
            draw.text((26,18),f'MODEL 1.2 · {ZH[label]} / {sub} · 第 {page}/10 页 · 原图 | LayerCAM 4×4 叠加',font=font(29,True),fill=INK)
            draw.text((26,65),'按 test_batch 原始索引排序，每类全部 1000 张；红字为误分类。完整双层对照见离线图集。',font=font(21),fill=MUTED)
            for position,index in enumerate(indices[start:start+100]):
                x,y=26+(position%10)*206,116+(position//10)*165
                parts=visual_components(dataset.images[index].transpose(1,2,0),[m[index] for m in maps],positive[index])
                sheet.paste(parts[0].resize((92,92),Image.Resampling.NEAREST),(x,y))
                sheet.paste(parts[2].resize((92,92),Image.Resampling.NEAREST),(x+96,y))
                draw.text((x,y+101),f'#{index:05d} →{ZH[predicted[index]]}',font=font(18,True),fill=TEAL if predicted[index]==label else '#AE4F3A')
                score=float(probabilities[index,predicted[index]])
                draw.text((x,y+130),f'P{"" if score>.9999 else "="}{probability_text(score)}',font=font(16),fill=MUTED)
            path=layer_root/'contact_sheets'/f'{sub}_{page:02d}.jpg'
            path.parent.mkdir(exist_ok=True)
            sheet.save(path,quality=93)
            contacts.append({'class_id':label,'page':page,'path':path.relative_to(output).as_posix()})
        print('LayerCAM contact sheets:',sub,flush=True)
    stats={
        'method':'LayerCAM','formula':'ReLU(sum_channels(ReLU(d logit_target / d A) * A))',
        'reference':'LayerCAM: Exploring Hierarchical Class Activation Maps for Localization, Jiang et al., 2021',
        'checkpoint_sha256':source['checkpoint_sha256'],'target_and_layers':'same targets and layers as Grad-CAM',
        'predicted_target_figures':10000,'true_target_error_figures':len(errors),'high_resolution_candidates':len(shortlist),
        'contact_sheets':len(contacts),'zero_positive_primary':int((~positive[:,0]).sum()),
        'zero_positive_auxiliary':int((~positive[:,1]).sum()),'single_vs_batch_cam_max_abs_difference':batch_error,
        'weights_unchanged':True,'predictions_match_gradcam_and_original':True,'elapsed_seconds':time.perf_counter()-started,
        'limitations':'No ground-truth segmentation or causal localization validation. A visually detailed map is not proof of better faithfulness.',
    }
    save_json(output/'layercam_manifest.json',stats)
    payload['layercam_shortlist']=shortlist
    payload['layercam_contacts']=contacts
    payload['layercam_manifest']=stats
    (output/'atlas_data.js').write_text('window.ATLAS_DATA='+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8')
    with (output/'samples.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(payload['items'][0]));writer.writeheader();writer.writerows(payload['items'])
    (output/'index.html').write_text(Path(__file__).with_name('gradcam_gallery.html').read_text(encoding='utf-8'),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
