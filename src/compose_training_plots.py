from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import json


def main():
    run_dir = Path('data') / 'checkpoints' / 'run_2025-12-24_09-12-36_high_effort'
    all_models_dir = run_dir / 'all models'
    visuals_dir = run_dir / 'visuals'
    visuals_dir.mkdir(parents=True, exist_ok=True)

    # collect per-model plot images
    imgs = []
    for i in range(1, 8):
        p = all_models_dir / f'model_{i}_training_plot.png'
        if p.exists():
            imgs.append(Image.open(p))

    if not imgs:
        print('No per-model training plot images found.')
        return

    # layout: 2 rows
    cols = 4
    rows = (len(imgs) + cols - 1) // cols
    widths, heights = zip(*(i.size for i in imgs))
    max_w = max(widths)
    max_h = max(heights)

    grid_w = cols * max_w
    grid_h = rows * max_h + 80
    out = Image.new('RGB', (grid_w, grid_h), (255,255,255))

    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype('arial.ttf', 18)
    except Exception:
        font = ImageFont.load_default()

    for idx, im in enumerate(imgs):
        r = idx // cols
        c = idx % cols
        x = c * max_w
        y = r * max_h
        out.paste(im.resize((max_w, max_h)), (x, y))
        draw.text((x+8, y+8), f'Model {idx+1}', fill='black', font=font)

    # annotate ensemble accuracy from summary.json
    summary_path = run_dir / 'summary.json'
    if summary_path.exists():
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            ensemble_acc = summary.get('ensemble_acc')
            if ensemble_acc is not None:
                text = f'Ensemble accuracy: {ensemble_acc*100:.2f}%'
                draw.text((8, grid_h-72), text, fill='red', font=font)

    out_path = visuals_dir / 'composed_training_plots.png'
    out.save(out_path, dpi=(150,150))
    print(f'Composed image saved: {out_path}')


if __name__ == '__main__':
    main()
