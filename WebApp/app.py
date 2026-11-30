from datetime import datetime
import json
import os
import threading
from flask import *
from werkzeug.utils import secure_filename
import label_image
import spiral_analysis

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_FILE = os.path.join(BASE_DIR, 'prediction_history.json')
ANALYSIS_DIR = os.path.join(BASE_DIR, 'static', 'analysis')
STAGE_KEYS = ('Normal', 'Stage1', 'Stage2', 'Severe')
STAGE_DESCRIPTIONS = {
    "brownspot": " → You are Normal. Keep Calm and Make Healthy Life",
    "Normal": " → You are Normal. Keep Calm and Make Healthy Life",
    "Severe": " → Neurodegenerative diseases are incurable and debilitating conditions that result in progressive degeneration and / or death of nerve cells. This causes problems with movement (called ataxias), mental functioning (called dementias) and affect a person's ability to move, speak and breathe[1]. Neurodegenerative disorders impact many families - these disorders are not easy for the individual nor their loved ones.",
    "Stage1": " → The most common neurodegenerative disorders are amyloidoses, tauopathies, α-synucleinopathies, and TDP-43 proteinopathies. The protein abnormalities in these disorders have abnormal conformational properties.",
    "Stage2": " → Neurodegenerative diseases are often presented as a distinct entity, however there is often overlap as you may have noted in the above descriptions, eg for AD and Lewy body pathologies. None of the neurodegenerative disorders have perfect diagnostic accuracy, and neuropathology will continue to be the gold standard for the foreseeable future.",
}
_history_lock = threading.Lock()


def _default_stats():
    """Return an empty prediction stats structure."""
    return {
        'counts': {stage: 0 for stage in STAGE_KEYS},
        'recent': [],
        'latest_visual': None,
    }


def _read_stats_unlocked():
    """Read and normalize stats from disk (caller must hold _history_lock)."""
    if not os.path.exists(HISTORY_FILE):
        return _default_stats()
    try:
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return _default_stats()

    counts = {stage: int(data.get('counts', {}).get(stage, 0)) for stage in STAGE_KEYS}
    recent = data.get('recent', [])
    if not isinstance(recent, list):
        recent = []
    latest_visual = data.get('latest_visual')
    if not isinstance(latest_visual, dict):
        latest_visual = None
    return {'counts': counts, 'recent': recent[:20], 'latest_visual': latest_visual}


def load_prediction_stats():
    """Load saved live prediction counts and recent scan entries."""
    with _history_lock:
        return _read_stats_unlocked()


def record_prediction(label, filename, visual=None):
    """Persist a completed prediction count, recent entry, and visual analysis."""
    normalized = 'Normal' if label.lower() == 'brownspot' else label
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with _history_lock:
        data = _read_stats_unlocked()
        if normalized in data['counts']:
            data['counts'][normalized] += 1
        entry = {
            'timestamp': timestamp,
            'filename': filename,
            'label': normalized,
        }
        if visual and isinstance(visual, dict):
            entry['tremor_index'] = visual.get('metrics', {}).get('tremor_index')
            data['latest_visual'] = {
                'timestamp': timestamp,
                'filename': filename,
                'label': normalized,
                **visual,
            }
        data['recent'].insert(0, entry)
        data['recent'] = data['recent'][:20]
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)


def build_analysis_description(label, metrics):
    """Build stage and visual-feature descriptions for the Analysis view."""
    normalized = 'Normal' if label.lower() == 'brownspot' else label
    raw_stage_desc = STAGE_DESCRIPTIONS.get(normalized, '').lstrip(' →').strip()

    if not isinstance(metrics, dict):
        return {
            'stage_description': raw_stage_desc,
            'visual_description': '',
        }

    tremor = metrics.get('tremor_index', 0)
    irregularity = metrics.get('irregularity_level', 'Unknown')
    segments = metrics.get('contour_count', 0)
    symmetry = metrics.get('symmetry_pct', 0)
    thickness = metrics.get('mean_stroke_width_px', 0)
    coverage = metrics.get('stroke_coverage_pct', 0)

    continuity = (
        'a continuous, unbroken spiral path'
        if segments <= 2
        else f'multiple fragmented stroke segments ({segments} contours)'
    )
    balance = (
        'well-balanced left-to-right drawing symmetry'
        if symmetry >= 75
        else 'uneven left-to-right stroke distribution'
    )
    visual_description = (
        f'Visual inspection indicates {irregularity.lower()} with a tremor index of '
        f'{tremor}/100, {continuity}, and {balance} ({symmetry}% symmetry). '
        f'Average stroke width is {thickness} px covering {coverage}% of the scan.'
    )
    return {
        'stage_description': raw_stage_desc,
        'visual_description': visual_description,
    }


def _classify_and_record(file_storage):
    """Save uploaded scan temporarily, classify it, generate visual analysis, and log it."""
    safe_name = secure_filename(file_storage.filename or '') or 'upload.png'
    file_path = os.path.join(BASE_DIR, safe_name)
    file_storage.save(file_path)
    try:
        label = load_image(file_path).title()
        try:
            visual = spiral_analysis.analyze_spiral(file_path, ANALYSIS_DIR)
        except Exception as exc:
            print(f'Visual spiral analysis skipped: {exc}')
            visual = None
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

    result = label + STAGE_DESCRIPTIONS.get(label, '')
    print(result)
    record_prediction(label, safe_name, visual=visual)
    return result


def load_image(image):
    text = label_image.main(image)
    return text

app = Flask(__name__)

@app.route('/')
@app.route('/first')
def first():
    return render_template('first.html')

 
  
    
@app.route('/login')
def login():
    return render_template('login.html')
@app.route('/chart')
def chart():
    stats = load_prediction_stats()
    counts = stats['counts']
    total_live = sum(counts.values())
    live_normal = counts['Normal']
    live_disease = counts['Stage1'] + counts['Stage2'] + counts['Severe']
    top_stage = max(counts, key=counts.get) if total_live > 0 else 'None yet'
    latest_visual = stats['latest_visual']
    if latest_visual:
        latest_visual = {
            **latest_visual,
            **build_analysis_description(
                latest_visual.get('label', ''),
                latest_visual.get('metrics'),
            ),
        }
    return render_template(
        'chart.html',
        live_counts=counts,
        total_live=total_live,
        live_normal=live_normal,
        live_disease=live_disease,
        top_stage=top_stage,
        recent_predictions=stats['recent'],
        latest_visual=latest_visual,
    )


@app.route('/chart/analyze', methods=['POST'])
def analyze_on_chart():
    """Run prediction and visual spiral analysis directly from the Analysis page."""
    uploaded = request.files.get('file')
    if uploaded and uploaded.filename:
        _classify_and_record(uploaded)
    return redirect(url_for('chart'))


@app.route('/chart/reset', methods=['POST'])
def reset_chart():
    """Clear saved live prediction counts and history."""
    with _history_lock:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(_default_stats(), f, indent=2)
    return redirect(url_for('chart'))


@app.route('/index')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        return _classify_and_record(request.files['file'])
    return render_template('index.html')

if __name__ == '__main__':
    app.run()