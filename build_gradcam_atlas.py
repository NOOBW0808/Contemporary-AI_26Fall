"""生成全部 CIFAR-10 测试图的 Grad-CAM 图集、原始响应与离线筛选页面。"""

import argparse
import csv
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import MODEL_DIR, TrainConfig
from data import load_cifar10
from evaluate import build_model_from_checkpoint
from gradcam import GradCAM
from utils import choose_device, environment_info, save_json, set_reproducibility


LAYERS = ["features.17", "features.12"]
ZH = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
ANIMALS = {2, 3, 4, 5, 6, 7}
BG, INK, MUTED, TEAL = "#F2F5F5", "#17313E", "#526975", "#087D81"
CMAP = matplotlib.colormaps["turbo"]


@lru_cache(maxsize=32)
def font(size=24, bold=False):
    # 可通过环境变量指定中文字体，避免依赖某台 Windows 电脑。
    candidates = [
        os.environ.get("CIFAR10_FONT"),
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise FileNotFoundError("未找到中文字体。请安装 Noto Sans CJK，或设置 CIFAR10_FONT 为中文字体文件路径。")


def probability_text(value):
    return ">99.99%" if value > .9999 else f"{value:.2%}"


def visual_components(rgb, maps, positive):
    originals = Image.fromarray(rgb)
    components = [originals]
    for heat, exists in zip(maps, positive):
        if exists:
            color = np.rint(CMAP(np.clip(heat, 0, 1))[..., :3] * 255).astype(np.uint8)
            # alpha 随响应变化：低响应透明，高响应最多叠加 55% 色彩。
            alpha = .55 * np.clip(heat, 0, 1)[..., None]
            overlay = np.rint(rgb * (1-alpha) + color * alpha).clip(0, 255).astype(np.uint8)
        else:
            color = np.zeros_like(rgb)
            overlay = rgb.copy()
        components.extend([Image.fromarray(color), Image.fromarray(overlay)])
    return components


def render_panel(rgb, maps, positive, index, true_id, predicted, target, score, output,
                 large=False, source="测试集", method="Grad-CAM"):
    scale = 2 if large else 1
    width, height = 1240*scale, 420*scale
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=22, color=INK, bold=False):
        draw.text((x*scale, y*scale), value, font=font(size*scale, bold), fill=color, anchor="lt")

    correct = true_id == predicted
    text(26, 18, f"MODEL 1.2  /  {method}  /  {source} #{index:05d}", 25, TEAL, True)
    text(26, 60, f"真实：{ZH[true_id]}    预测：{ZH[predicted]}    {'正确' if correct else '误分类'}", 23)
    text(670, 60, f"解释目标：{ZH[target]}    P(目标){'' if score>.9999 else '='}{probability_text(score)}", 23, TEAL, True)
    labels = ["原图 · 32×32", "最后卷积层 · 4×4", "4×4 热力图叠加", "前一卷积块 · 8×8", "8×8 热力图叠加"]
    xs = [26, 270, 514, 758, 1002]
    components = visual_components(rgb, maps, positive)
    for position, (x, component, label) in enumerate(zip(xs, components, labels)):
        text(x, 104, label, 20, INK, True)
        tile = component.resize((212*scale, 212*scale), Image.Resampling.NEAREST)
        image.paste(tile, (x*scale, 140*scale))
        if position in (1, 3) and not positive[(position-1)//2]:
            text(x+18, 228, "无正向响应", 23, "#FFFFFF", True)
    text(26, 371, "蓝色低响应 → 红色高响应；每张/每层独立缩放。4×4 与 8×8 均上采样，不代表像素级定位。", 19, MUTED)
    text(26, 397, "依据目标类别的 logit 求梯度；固定权重、eval 模式。热区是模型解释线索，非物体分割标注。", 16, MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, compress_level=2)
    return components


def prepare_maps(model, dataset, device, batch_size, output):
    count = len(dataset)
    all_logits = np.empty((count, 10), dtype=np.float32)
    maps = [np.empty((count, 32, 32), dtype=np.float32) for _ in LAYERS]
    raw = [np.empty((count, size, size), dtype=np.float32) for size in (4, 8)]
    positive = np.empty((count, 2), dtype=bool)
    true_maps = [np.zeros((count, 32, 32), dtype=np.float32) for _ in LAYERS]
    true_raw = [np.zeros((count, size, size), dtype=np.float32) for size in (4, 8)]
    true_positive = np.zeros((count, 2), dtype=bool)
    maximum_batch_error = 0.0
    with GradCAM(model, LAYERS) as cam:
        for start in range(0, count, batch_size):
            stop = min(start+batch_size, count)
            images = torch.stack([dataset[i][0] for i in range(start, stop)]).to(device)
            result = cam.compute(images)
            all_logits[start:stop] = result["logits"].numpy()
            for j, name in enumerate(LAYERS):
                maps[j][start:stop] = result["maps_32"][name].numpy()
                raw[j][start:stop] = result["raw_maps"][name].numpy()
                positive[start:stop, j] = result["positive"][name].numpy()
            wrong = np.flatnonzero(result["targets"].numpy() != dataset.labels[start:stop])
            if len(wrong):
                result_true = cam.compute(images[wrong], torch.tensor(dataset.labels[start:stop][wrong], device=device))
                for j, name in enumerate(LAYERS):
                    true_maps[j][start+wrong] = result_true["maps_32"][name].numpy()
                    true_raw[j][start+wrong] = result_true["raw_maps"][name].numpy()
                    true_positive[start+wrong, j] = result_true["positive"][name].numpy()
            if start == 0:
                single = cam.compute(images[:1])
                for name in LAYERS:
                    error = float((single["maps_32"][name][0] - result["maps_32"][name][0]).abs().max())
                    maximum_batch_error = max(maximum_batch_error, error)
                    torch.testing.assert_close(single["maps_32"][name][0], result["maps_32"][name][0], rtol=2e-4, atol=2e-5)
            if start % (batch_size*10) == 0 or stop == count:
                print(f"Grad-CAM {stop}/{count}", flush=True)
    predicted = all_logits.argmax(1)
    errors = np.flatnonzero(predicted != dataset.labels)
    np.savez_compressed(output / "raw_gradcam.npz", logits=all_logits, labels=dataset.labels, predictions=predicted,
                        predicted_target_cam_4x4=raw[0], predicted_target_cam_8x8=raw[1],
                        predicted_target_positive=positive, error_indices=errors,
                        true_target_cam_4x4=true_raw[0][errors], true_target_cam_8x8=true_raw[1][errors],
                        true_target_positive=true_positive[errors])
    return all_logits, maps, positive, true_maps, true_positive, maximum_batch_error


def render_contact_sheets(dataset, probabilities, predicted, maps, positive, output):
    contacts = []
    for label, name in enumerate(dataset.class_names):
        indices = np.flatnonzero(dataset.labels == label)
        for page, start in enumerate(range(0, len(indices), 100), 1):
            sheet = Image.new("RGB", (2100, 1800), BG)
            draw = ImageDraw.Draw(sheet)
            draw.text((26, 18), f"MODEL 1.2 · {ZH[label]} / {name} · 第 {page}/10 页 · 原图 | 4×4 Grad-CAM 叠加", font=font(29, True), fill=INK)
            draw.text((26, 65), "按 test_batch 原始索引排序，每类全部 1000 张；红字为误分类。完整双层对照见离线图集。", font=font(21), fill=MUTED)
            for position, index in enumerate(indices[start:start+100]):
                x, y = 26+(position%10)*206, 116+(position//10)*165
                parts = visual_components(dataset.images[index].transpose(1,2,0),
                                          [maps[0][index], maps[1][index]], positive[index])
                sheet.paste(parts[0].resize((92,92),Image.Resampling.NEAREST),(x,y))
                sheet.paste(parts[2].resize((92,92),Image.Resampling.NEAREST),(x+96,y))
                color = TEAL if predicted[index] == label else "#AE4F3A"
                draw.text((x,y+101),f"#{index:05d}  →{ZH[predicted[index]]}",font=font(18,True),fill=color)
                score=float(probabilities[index,predicted[index]])
                draw.text((x,y+130),f"P{'' if score>.9999 else '='}{probability_text(score)}",font=font(16),fill=MUTED)
            path = output / "contact_sheets" / f"{name}_{page:02d}.jpg"
            path.parent.mkdir(exist_ok=True)
            sheet.save(path, quality=93)
            contacts.append({"class_id": label, "page": page, "path": path.relative_to(output).as_posix()})
        print(f"Contact sheets: {name} 1000/1000", flush=True)
    return contacts


def render_shortlist(dataset, probabilities, predicted, maps, positive, output):
    chosen = []
    # 供初筛：每类抽取 12 张正确、双层均有正响应的样本，覆盖置信度区间。
    # 规则不评价热区是否落在物体上；完整 10000 张均保留。
    for label in range(10):
        candidates = np.flatnonzero((dataset.labels == label) & (predicted == label) & positive.all(1))
        order = candidates[np.argsort(probabilities[candidates, label])]
        ranks = np.rint(np.linspace(.35, .97, min(12, len(order)))*(len(order)-1)).astype(int)
        for index in np.unique(order[ranks]):
            chosen.append(int(index))
            render_panel(dataset.images[index].transpose(1,2,0), [m[index] for m in maps], positive[index],
                         int(index), label, int(predicted[index]), int(predicted[index]),
                         float(probabilities[index,predicted[index]]),
                         output / "report_candidates" / dataset.class_names[label] / f"test_{index:05d}.png", large=True)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="全量重训后的 final_model.pt")
    parser.add_argument("--data-dir", type=Path, default=TrainConfig().data_dir)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR / "gradcam_atlas")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size 必须为正整数")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    set_reproducibility(checkpoint["config"]["seed"])
    device = choose_device("auto")
    model = build_model_from_checkpoint(checkpoint).to(device).eval()
    # 不累积参数梯度；解释只对输入建立图，不调用优化器或 backward 更新权重。
    model.requires_grad_(False)
    before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    dataset = load_cifar10(args.data_dir, "test")
    assert dataset.augmentation == "none" and checkpoint["class_names"] == dataset.class_names
    logits, maps, positive, true_maps, true_positive, batch_error = prepare_maps(model, dataset, device, args.batch_size, output)
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    predicted = logits.argmax(1)
    correct = predicted == dataset.labels
    source_metrics = json.loads((args.checkpoint.parent / "test_metrics.json").read_text(encoding="utf-8"))
    assert int(correct.sum()) == source_metrics["correct"]
    expected_class_correct = [item["correct"] for item in source_metrics["per_class"]]
    assert [int(correct[dataset.labels==i].sum()) for i in range(10)] == expected_class_correct
    assert all(torch.equal(before[name], value.cpu()) for name, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(not module._forward_hooks for module in model.modules())
    items = []
    for index in range(len(dataset)):
        label, prediction = int(dataset.labels[index]), int(predicted[index])
        sub = dataset.class_names[label]
        relative = f"images/{sub}/test_{index:05d}.png"
        components = render_panel(dataset.images[index].transpose(1,2,0), [m[index] for m in maps], positive[index],
                                  index, label, prediction, prediction, float(probabilities[index,prediction]), output / relative)
        thumb = Image.new("RGB", (384, 128))
        for j, position in enumerate([0,2,4]):
            thumb.paste(components[position].resize((128,128),Image.Resampling.NEAREST),(j*128,0))
        thumb_path = output / "thumbnails" / sub / f"test_{index:05d}.jpg"
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        thumb.save(thumb_path, quality=91)
        alternative = ""
        if not correct[index]:
            alternative = f"errors_true_target/{sub}/test_{index:05d}.png"
            render_panel(dataset.images[index].transpose(1,2,0), [m[index] for m in true_maps], true_positive[index],
                         index, label, prediction, label, float(probabilities[index,label]), output / alternative)
        items.append({"id":index, "label":label, "prediction":prediction, "correct":bool(correct[index]),
                      "confidence":round(float(probabilities[index,prediction]),7),
                      "p_true":round(float(probabilities[index,label]),7), "positive4":bool(positive[index,0]),
                      "positive8":bool(positive[index,1]), "image":relative,
                      "thumbnail":thumb_path.relative_to(output).as_posix(), "alternative":alternative})
        if (index+1)%500 == 0:
            print(f"Rendered panels: {index+1}/10000", flush=True)
    shortlist = render_shortlist(dataset, probabilities, predicted, maps, positive, output)
    contacts = render_contact_sheets(dataset, probabilities, predicted, maps, positive, output)
    with (output / "samples.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    with args.checkpoint.open("rb") as file:
        checkpoint_hash=hashlib.file_digest(file,"sha256").hexdigest()
    manifest = {
        "method":"Grad-CAM", "source_checkpoint":str(args.checkpoint.resolve()),
        "data_dir":str(args.data_dir.resolve()),
        "checkpoint_sha256":checkpoint_hash, "model_version":"1.2", "model_kwargs":checkpoint["model_kwargs"],
        "test_sample_count":len(dataset), "correct":int(correct.sum()), "test_accuracy":float(correct.mean()),
        "animal_sample_count":int(np.isin(dataset.labels,list(ANIMALS)).sum()),
        "predicted_target_figures":len(items), "true_target_error_figures":int((~correct).sum()),
        "high_resolution_candidates":len(shortlist), "contact_sheets":len(contacts),
        "main_target":"predicted class logit; misclassified examples additionally explain the true-class logit",
        "layers":[{"name":LAYERS[0],"shape":[256,4,4],"role":"last convolution, primary"},
                  {"name":LAYERS[1],"shape":[128,8,8],"role":"previous block convolution, auxiliary"}],
        "formula":"alpha_k=mean_ij(d logit_target / d A_kij); CAM=ReLU(sum_k alpha_k*A_k)",
        "normalization":"divide each image/layer CAM by its own positive maximum; zero CAM stays zero",
        "upsampling":"bilinear to 32x32, align_corners=False; enlarged displayed pixels use nearest-neighbor",
        "overlay":"RGB*(1-alpha)+turbo(CAM)*alpha, alpha=0.55*CAM",
        "zero_positive_primary":int((~positive[:,0]).sum()), "zero_positive_auxiliary":int((~positive[:,1]).sum()),
        "checks":{"weights_unchanged":True,"parameter_gradients_not_accumulated":True,"hooks_removed":True,
                  "total_and_per_class_predictions_match_saved_test_metrics":True,
                  "single_vs_batch_cam_max_abs_difference":batch_error},
        "shortlist_rule":"12/class, correct and positive in both layers, confidence quantiles 0.35..0.97; "
                         "not a measure of localization quality; full test set retained",
        "environment":environment_info(device), "elapsed_seconds":time.perf_counter()-start,
    }
    save_json(output / "manifest.json",manifest)
    payload={"classes":dataset.class_names,"zh":ZH,"items":items,"shortlist":shortlist,"contacts":contacts,"manifest":manifest}
    (output / "atlas_data.js").write_text("window.ATLAS_DATA="+json.dumps(payload,ensure_ascii=False,separators=(",",":"))+";\n",encoding="utf-8")
    template=Path(__file__).with_name("gradcam_gallery.html")
    (output / "index.html").write_text(template.read_text(encoding="utf-8"),encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
