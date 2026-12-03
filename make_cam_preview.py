"""给全量关注区域图集制作可直接插入报告的六类动物预览。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from build_gradcam_atlas import BG, INK, MUTED, TEAL, ZH, font, probability_text, visual_components
from config import MODEL_DIR, TrainConfig
from data import load_cifar10


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=MODEL_DIR/'gradcam_atlas')
    parser.add_argument('--data-dir',type=Path,default=TrainConfig().data_dir)
    args=parser.parse_args()
    root=args.output_dir
    data=load_cifar10(args.data_dir,'test')
    indices=[25,7291,2182,16,3918,17]
    records=[]
    with np.load(root/'raw_layercam.npz') as source:
        for index in indices:
            maps=[]
            for name in ['predicted_target_cam_4x4','predicted_target_cam_8x8']:
                array=source[name][index]
                normalized=array/max(float(array.max()),1e-30)
                maps.append(F.interpolate(torch.from_numpy(normalized)[None,None],size=(32,32),mode='bilinear',align_corners=False)[0,0].numpy())
            label=int(source['labels'][index]);prediction=int(source['predictions'][index])
            probability=float(source['probabilities'][index,prediction])
            records.append((index,label,prediction,probability,maps))
    canvas=Image.new('RGB',(1800,1150),BG)
    draw=ImageDraw.Draw(canvas)
    draw.text((40,24),'MODEL 1.2  /  LayerCAM  /  六类动物关注区域示例',font=font(38,True),fill=INK)
    draw.text((42,83),'左：原图   中：最后卷积层 4×4 叠加   右：前一卷积块 8×8 叠加',font=font(25),fill=MUTED)
    for position,(index,label,prediction,probability,maps) in enumerate(records):
        x=40+(position%3)*590;y=150+(position//3)*440
        draw.rounded_rectangle((x-8,y-8,x+558,y+401),radius=18,fill='#FFFFFF')
        draw.text((x+8,y+10),f'{ZH[label]} · 测试集 #{index:05d}',font=font(28,True),fill=INK)
        draw.text((x+8,y+59),f'预测：{ZH[prediction]}  P{"" if probability>.9999 else "="}{probability_text(probability)}',font=font(22),fill=TEAL)
        parts=visual_components(data.images[index].transpose(1,2,0),maps,[True,True])
        for j,k in enumerate([0,2,4]):
            canvas.paste(parts[k].resize((170,170),Image.Resampling.NEAREST),(x+j*184,y+112))
            draw.text((x+j*184+15,y+299),['原图','4×4 叠加','8×8 叠加'][j],font=font(21),fill=MUTED)
        draw.text((x+8,y+354),'解释目标：模型预测类别；红色为相对高响应。',font=font(18),fill=MUTED)
    draw.text((42,1058),'热区为梯度与激活的可视化线索，不是物体分割或因果证明；4×4 / 8×8 均放大显示。',font=font(24),fill=MUTED)
    draw.text((42,1102),'全部 10,000 张测试图与 Grad-CAM 对照均可在 index.html 中筛选、收藏。',font=font(23),fill=MUTED)
    canvas.save(root/'动物关注区域示例.png',dpi=(300,300))
    (root/'preview_samples.json').write_text(json.dumps({'method':'LayerCAM','test_indices':indices,'selection':'illustrative animal images selected for visible animal features from full atlas and candidate sheet; not a localization benchmark; all test examples retained'},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(root/'动物关注区域示例.png')


if __name__=='__main__':
    main()
