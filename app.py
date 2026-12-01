from pathlib import Path
import json
import math
import joblib
import pandas as pd
import gradio as gr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
info = json.loads((ROOT / 'model_info.json').read_text())
model = joblib.load(ROOT / 'wine_premium_pipeline.joblib')
features = info['features']
ranges = info['feature_ranges_train']
reference = info.get('premium_medians_train', {})
units = ['g/L','g/L','g/L','g/L','g/L','mg/L','mg/L','g/cm³','','g/L','% vol']

def predict(wine_type, *values):
    if wine_type not in info['wine_type_values']:
        raise gr.Error('Select a valid wine type.')
    row = {'wine_type': wine_type}
    for name, value in zip(ranges, values):
        if value is None or not math.isfinite(value) or not ranges[name]['min'] <= value <= ranges[name]['max']:
            raise gr.Error(f'{name}: enter a value between {ranges[name]["min"]} and {ranges[name]["max"]}.')
        row[name] = value
    if row['free sulfur dioxide'] > row['total sulfur dioxide']:
        raise gr.Error('Free sulfur dioxide cannot exceed total sulfur dioxide.')
    frame = pd.DataFrame([row], columns=features)
    premium = int(model.predict(frame)[0]) == 1
    score = float(model.predict_proba(frame)[0, list(model.classes_).index(1)])
    action = 'Send this batch for professional premium tasting.' if premium else 'Consider standard grading or further review; do not rule out premium quality solely from this model.'
    result = f'## {"Premium" if premium else "Standard"}\n**Premium model score: {score:.1%}**\n\n{action}\n\nThis score is not a calibrated probability or a quality certification.'
    ref = reference.get(wine_type, {})
    names = list(ranges)
    medians = [ref.get(n, ranges[n]['median']) for n in names]
    fig, ax = plt.subplots(figsize=(8,5), layout='constrained')
    y = list(range(len(names)))
    ax.barh([i-.18 for i in y], [100*row[n]/m for n,m in zip(names,medians)], height=.34, color='#762b48', label='Your wine')
    ax.barh([i+.18 for i in y], [100]*len(y), height=.34, color='#b9a5ad', label='Reference median')
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlabel('Percentage of reference median (100% = reference)')
    ax.set_title(f'Training premium medians — {wine_type}' if ref else 'All training wines — feature medians')
    ax.legend(); ax.spines[['top','right']].set_visible(False)
    plt.close(fig)
    return result, fig

with gr.Blocks(title='Wine Quality Predictor') as demo:
    gr.Markdown('# Wine Quality Predictor\nICT336 Machine Learning · Group Dell\n\nScreen wine batches using laboratory measurements before professional tasting.')
    with gr.Row():
        with gr.Column():
            wine = gr.Dropdown(info['wine_type_values'], value='white', label='Wine type')
            inputs = []
            for (name, bounds), unit in zip(ranges.items(), units):
                inputs.append(gr.Number(value=bounds['median'], label=f'{name.title()} ({unit})' if unit else name, info=f'Training range: {bounds["min"]}–{bounds["max"]}'))
            submit = gr.Button('Predict wine quality', variant='primary')
        with gr.Column():
            result = gr.Markdown('Enter measurements and select Predict.')
            chart = gr.Plot(label='Laboratory comparison')
            gr.Markdown('Reference values are descriptive, not quality thresholds. The chart uses premium training medians if exported; otherwise it uses all training wines.')
    submit.click(predict, inputs=[wine,*inputs], outputs=[result,chart], api_name=False, queue=False)
    gr.Markdown(f'''## About the model
{info['model']}

| Metric | Result |
|---|---:|
| Test F1 | {info['test_f1']:.4f} |
| Dummy baseline F1 | {info['baseline_dummy_test_f1']:.4f} |
| Precision | {info['test_precision']:.2%} |
| Recall | {info['test_recall']:.2%} |
| Tuned CV F1 | {info['cv_f1_tuned']:.4f} |
| Training / test samples | {info['n_train']} / {info['n_test']} |
| Red wine recall | {info['fairness_recall_red_test']:.2%} |
| White wine recall | {info['fairness_recall_white_test']:.2%} |
| Recall gap | {info['fairness_recall_gap_test']:.2%} |

**Success criterion:** {info['success_criterion']} — {'Met' if info['criterion_met'] else 'Not met'}.

## Data, limitations and privacy
{info['dataset']}. [Dataset source](https://archive.ics.uci.edu/dataset/186/wine+quality).

{info['limits']} The model can miss premium wines and flag standard wines incorrectly. Use professional tasting for final decisions.

The application does not save submitted measurements to files or databases. Hosting infrastructure may process ordinary technical request logs.
''')

if __name__ == '__main__':
    demo.launch(theme=gr.themes.Soft(primary_hue='rose'), css='.gradio-container {max-width: 1100px !important;} footer {visibility: hidden;}', show_error=True)
