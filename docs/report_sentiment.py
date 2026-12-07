import json
from datetime import date
from pathlib import Path

import markdown
import nbformat
from nbclient import NotebookClient
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'sentiment_artifacts'


def load(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def pct(value):
    return f'{value:.2%}' if value is not None else '—'


def table(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '| ' + ' | '.join(['---'] * len(head)) + ' |',
                      *(' | '.join(['', *(str(value).replace('|', '\\|') for value in row), '']) for row in rows)])


def findings():
    audit = load('split_audit.json')
    eda = load('data_exploration.json')
    selection = load('model_selection.json')
    test = load('test_evaluation.json')
    examples = load('independent_review_results.json')
    environment = load('training_environment.json')
    parity = load('deployment/parity.json')
    conversion = load('tfjs_export_status.json')
    smoke = load('browser_verification.json')
    if conversion['status'] == 'exported':
        conversion_summary = f"[Notebook-format graph archive]({conversion['archive']}) generated alongside the Python archive."
        if conversion.get('tensorflowjs_cpu_inference_verified'):
            conversion_summary += f" TensorFlow.js matched all three fixtures within {conversion['max_tensorflowjs_difference']:.2g}."
    else:
        conversion_summary = (f"Conversion failed with `{conversion['exception']}`. The [converter log and status](tfjs_export_status.json) "
                              'record the blocker. The Python archive is the tested submission artifact.')
    runs = {run['name']: run for path in sorted((OUT / 'experiments').glob('*/result.json'))
            for run in [json.loads(path.read_text(encoding='utf-8'))]}
    chosen = runs[selection['selected']]
    primary = runs['bilstm']
    random = runs['bilstm_random']
    frozen = runs['bilstm_frozen']
    stats = audit['split_statistics']['train']
    movie_id, overlap = next(iter(audit['train_test_movie_overlap'].items()))
    error_notes = load('test_error_notes.json')
    rating_notes = load('rating_example_notes.json')

    brief = (f"The final **{chosen['description']}** checkpoint achieved **{pct(test['accuracy'])}** accuracy, "
             f"**{test['f1']:.4f}** binary F1, and **{test['roc_auc']:.4f}** ROC-AUC on 25,000 official test reviews. "
             f"It was selected using validation data before test scoring.")
    business = """## 1. Business understanding

The intended reader is an English-speaking movie reviewer who wants a quick second opinion on a review’s polarity. The app accepts raw review text and returns a positive-class score and a sentiment or uncertainty status. A confident polarity reversal can misrepresent the writer, so the interface provides a review prompt when the score is close to the decision threshold. A narrower benchmark evaluates every official review at 0.5. The adapted project target is about 88–90% test accuracy. Star prediction and the original two-star MAE criterion require a separate experiment. Instructor agreement on the binary target and use of BiLSTM as the primary model remains unconfirmed.
"""
    split_table = table(['Split', 'Original', 'Used', 'Negative', 'Positive'], [
        ('Training', '20,000', f"{stats['count']:,}", f"{stats['classes']['0']:,}", f"{stats['classes']['1']:,}"),
        ('Validation', '5,000', '5,000', '2,500', '2,500'),
        ('Official test', '25,000', '25,000', '12,500', '12,500'),
    ])
    rating_table = table(['Rating', 'Train count', 'Train median tokens', 'Test count', 'Test median tokens'], [
        (rating, row['count'], f"{row['median_tokens']:.0f}", test['by_rating'][rating]['count'],
         f"{test['by_rating'][rating]['median_tokens']:.0f}") for rating, row in eda['lengths_by_rating']['train'].items()
    ])
    markers = '\n'.join(f"- {band} stars → {', '.join(words)}" for band, words in eda['training_lexical_markers'].items())
    rating_examples = table(['Rating', 'Training review', 'Reading notes'], [
        (rating, f"`{row['path']}`", rating_notes[rating]) for rating, row in eda['training_rating_examples'].items()
    ])
    data = f"""## 2. Data understanding

{split_table}

The saved Word2Vec manifests supplied the exact 20,000/5,000 labeled split. Supervised fitting excluded **130** matches to held-out text and **69** within-training duplicates. No conflicting-label groups remained among the training candidates, and no normalized training fingerprints appeared in either holdout. The Word2Vec removals also included 343 unlabeled held-out matches and 773 unlabeled duplicates. The validation and official test sets shared 20 normalized fingerprints. All held-out reviews remain in their original splits. The supplied movie URLs show one train/test title (`{movie_id}`) with {len(overlap['train'])} fitting and {len(overlap['test'])} test reviews. The original stratified validation split shares {audit['movie_overlap_counts']['train/validation']:,} titles with effective training. These facts qualify the independence of the benchmark. [Audit and hashes](split_audit.json)

{rating_table}

Training token markers below are ranked by one-band-versus-rest standardized smoothed log odds for alphabetic tokens occurring at least 100 times. They describe the training text and do not enter the classifier separately.

{markers}

{rating_examples}
"""
    features = table(['Feature', 'Source and transformation', 'Rationale', 'Web computation'], [
        ('512 ordered token IDs', 'Raw review → HTML decode/strip, NFKC, apostrophes, lowercase, whitespace, sentence/token boundaries, Word2Vec vocabulary lookup',
         'Preserves order, punctuation, negation, and contraction cues', 'Shared versioned Python tokenizer and saved vocabulary'),
        ('Fixed-length padded sequence', 'First and last 256 IDs for long reviews, right-pad with zero',
         'Keeps openings and conclusions within a fixed input budget', 'Shared `encode_tokens` function'),
    ])
    prep = f"""## 3. Data preparation and integrity

{features}

Training review token-length percentiles 50/90/95/99 were {', '.join(f'{value:.0f}' for value in stats['length_percentiles'].values())}. Length 512 truncated **{pct(stats['truncated_fraction'])}** of training reviews, and training token-level OOV was **{pct(stats['oov_token_rate'])}**. Padding covers {pct(stats['padding_fraction'])} of training input positions. The 48,724 learned words keep their saved row order. IDs 0 and 1 are reserved for padding and unknown words. The 48,726 × 128 float32 matrix exactly reproduces the saved Word2Vec rows. Rating only defines the class and an evaluation cohort. Review length and OOV rate are used for diagnostics, with known-word rules additionally applied by the app. [Initial embedding matrix](embedding_matrix.npy) · [Final preprocessing](deployment/preprocessing.json) · [Golden fixtures](deployment/golden_examples.json)
"""
    order = ['average', 'textcnn', 'bilstm', 'bilstm_random', 'bilstm_frozen']
    comparison = table(['Run', 'Best epoch', 'Val. accuracy', 'Val. F1', 'Val. BCE', 'Trainable params', 'Checkpoint MiB', 'Latency ms', 'Train min'], [
        (name, row['best_epoch'], pct(row['validation']['accuracy']), f"{row['validation']['f1']:.4f}",
         f"{row['validation']['binary_cross_entropy']:.4f}", f"{row['trainable_parameters']:,}",
         f"{row['checkpoint_bytes']/1024**2:.1f}", f"{row['latency_ms']:.2f}", f"{row['training_seconds']/60:.1f}")
        for name in order for row in [runs[name]]
    ])
    delta = (primary['validation']['f1'] - random['validation']['f1']) * 100
    versus = (primary['validation']['f1'] - frozen['validation']['f1']) * 100
    support = 'supports' if delta > 0 else 'does not support'
    benchmark = selection['validation_majority_baseline']
    probe = load('sanity_probe.json')
    fastest = min(runs.values(), key=lambda row: row['latency_ms'])
    ranking = ', '.join(row['name'] for row in sorted(runs.values(), key=lambda row: -row['validation']['f1']))
    modeling = f"""## 4. Modeling and validation

{comparison}

Each experiment started with fresh optimizer state and seed 42. A separate 32-review overfit check reached {pct(probe['restored_training_metrics']['accuracy'])} accuracy in {probe['epochs']} epochs before the primary fit. The primary Word2Vec BiLSTM used {primary['parameters']:,} parameters, masked right padding, and updated the embedding weights during training. All five runs used Adam, binary cross-entropy, batch size 64, at most 20 epochs, and the same early stopping and plateau rules. The majority-class validation baseline was {pct(benchmark['accuracy'])} accuracy and {benchmark['macro_f1']:.4f} macro F1. Latency uses the notebook’s warmed-up, single-review `predict` call on the same {environment['gpu'][0]['device_name'] if environment['gpu'] else 'CPU'} host for every checkpoint. The `.keras` checkpoint sizes include optimizer state. [Pre-run expectations](experiment_expectations.json) · [Restored metrics](experiment_comparison.csv) · [Training environment](training_environment.json) · [Dependency lock](requirements-training-lock.txt)

**Selection.** {selection['rule']} This selected **{chosen['name']}** with validation F1 {chosen['validation']['f1']:.4f}, validation loss {chosen['validation']['binary_cross_entropy']:.4f}, and {chosen['latency_ms']:.2f} ms single-review latency. Candidate F1 ranged from {min(row['validation']['f1'] for row in runs.values()):.4f} to {max(row['validation']['f1'] for row in runs.values()):.4f}.

**Expectations and outcomes.** The expected architecture order was BiLSTM, TextCNN, then masked averaging. Across all five runs, the observed F1 order was {ranking}. The quickest measured single-review run was **{fastest['name']}**. Random initialization reached its best validation loss at epoch {random['best_epoch']}, with fine-tuned Word2Vec reaching its minimum at epoch {primary['best_epoch']}. Early convergence and best validation quality are different observations.

**Research question.** Does IMDb-trained Word2Vec improve the BiLSTM over a random initialization? The fine-tuned model’s validation F1 differed by {delta:+.2f} percentage points versus random initialization and {versus:+.2f} versus frozen Word2Vec. This single-seed result {support} the initialization hypothesis under the tested settings. Seed-to-seed variation was unmeasured.

Maas et al. introduced the IMDb benchmark and combined document semantic representations, supervised sentiment information, and bag-of-words features. Their linear SVM with the full representation, additional unlabeled reviews, and bag-of-words features obtained 88.89% accuracy on their IMDb benchmark in Table 2. Their classifier protocol used the original 25,000 labeled training reviews. This experiment used a smaller supervised fit split and selected a neural model on a separate validation set. Mikolov et al. developed the Skip-gram negative-sampling and subsampling objectives used to learn the starting word vectors. The supervised experiment predicts review polarity with binary cross-entropy. [Maas et al., 2011](https://ai.stanford.edu/~amaas/papers/wvSent_acl2011.pdf) · [Mikolov et al., 2013](https://arxiv.org/abs/1310.4546)
"""
    metric_table = table(['Metric', 'Official test'], [
        ('Accuracy', pct(test['accuracy'])), ('Precision', f"{test['precision']:.4f}"),
        ('Recall', f"{test['recall']:.4f}"), ('Binary F1', f"{test['f1']:.4f}"),
        ('Macro F1', f"{test['macro_f1']:.4f}"), ('ROC-AUC', f"{test['roc_auc']:.4f}"),
        ('Binary cross-entropy', f"{test['binary_cross_entropy']:.4f}"),
        ('Support (negative, positive)', '12,500, 12,500'),
    ])
    cohort_tables = '\n\n'.join(f"### By {title}\n\n" + table(['Bucket', 'Reviews', 'Accuracy', 'Error rate'], [
        (bucket, f"{row['count']:,}", pct(row['accuracy']), pct(row['error_rate'])) for bucket, row in test[key].items()
    ]) for title, key in [('original star rating', 'by_rating'), ('original token count', 'by_length'), ('OOV token fraction', 'by_oov_rate')])
    mistakes = table(['Review', 'Stars', 'Label', 'Positive score', 'Tokens', 'OOV', 'Reading notes'], [
        (f"`{row['path']}`", row['rating'], 'positive' if row['label'] else 'negative', f"{row['score']:.6f}",
         f"{row['length']:,}" + (' (truncated)' if row['truncated'] else ''), pct(row['oov_rate']), error_notes[row['path']])
        for row in test['highest_confidence_errors']
    ])
    original_rows = table(['Tone', 'Expected', 'Positive score', 'App result'], [
        (item['tone'], 'out of scope' if item['label'] is None else 'positive' if item['label'] else 'negative',
         f"{item['score']:.3f}", item['ui_result']) for item in examples['examples']
    ])
    neutral = [item for item in examples['examples'] if item['label'] is None]
    neutral_uncertain = sum(item['ui_result'] == 'uncertain' for item in neutral)
    coverage = selection['confidence']['selected_rules']
    starting = selection['confidence']['starting_rules']
    test_policy = test['confidence_policy']
    matrix = test['confusion_matrix']
    evaluation = f"""## 5. Final evaluation

{metric_table}

Confusion matrix in negative/positive order is `[[{matrix[0][0]}, {matrix[0][1]}], [{matrix[1][0]}, {matrix[1][1]}]]`, with true classes as rows. Majority baseline accuracy was {pct(test['majority_baseline']['accuracy'])} and macro F1 was {test['majority_baseline']['macro_f1']:.4f}. The adapted 88% accuracy target was {'reached' if test['accuracy'] >= .88 else 'missed'}. Test scoring followed validation-only model and policy selection. Accuracy was {pct(test['validation_overlap']['sensitivity_excluding_overlaps']['accuracy'])} after excluding the validation text matches for sensitivity analysis and {pct(test['movie_overlap']['sensitivity_excluding_overlaps']['accuracy'])} after excluding reviews for the shared movie. The official metric retains all 25,000 reviews. [Full predictions](test_predictions.csv) · [Machine-readable evaluation](test_evaluation.json)

{cohort_tables}

### Highest-confidence errors

{mistakes}

All ten were false positives. Several reviews explicitly recommend the film or give a high rating in the prose even though the filename supplies a negative label. Others give qualified recommendations, praise a related film, or use negation whose scope depends on context. None of the ten is a clear sarcasm reversal, and none was truncated. One franchise-heavy review had about 5% OOV tokens, while several had none. The independently written ironic reviews give a separate view of sarcasm.

### Independent writing exercise

The model scored {pct(examples['labeled_accuracy'])} across {examples['labeled']} clearly labeled independent reviews at threshold 0.5. Of {examples['neutral']} neutral cases, {neutral_uncertain} fell in the uncertainty band. Neutral reviews have no target polarity under the binary label definition. A small AI-authored set illustrates behavior and gives limited evidence about real review distributions. [Review texts and scores](independent_review_results.json)

{original_rows}

### Uncertainty policy

On validation, the starting policy gave {pct(starting['coverage'])} coverage and {pct(starting['selective_accuracy'])} selective accuracy. The frozen policy uses at least {coverage['input_quality']['min_known_word_tokens']} known word tokens, at most {pct(coverage['input_quality']['max_unknown_word_fraction'])} unknown word tokens, and an uncertainty band of {coverage['uncertainty']['lower']:.2f}–{coverage['uncertainty']['upper']:.2f}. Validation coverage was {pct(coverage['coverage'])} with {pct(coverage['selective_accuracy'])} selective accuracy. Test coverage was {pct(test_policy['coverage'])} with {pct(test_policy['selective_accuracy'])} selective accuracy. The benchmark remains the 0.5 decision on the full split. [Threshold sweep](model_selection.json)
"""
    deployment = f"""## 6. Deployment

Flask uses Python tokenization and TensorFlow inference with a serialized Keras model and vocabulary. The browser only submits the text and renders the result. The application was verified on the loopback WSGI server at `http://127.0.0.1:8080/` with {smoke['endpoint_checks']} browser/API checks. The user selected local deployment and an archive. CPU SavedModel parity was within {parity['max_saved_model_difference']:.2g}, Keras reload parity was within {parity['max_keras_reload_difference']:.2g}, and API parity was within {parity['max_flask_difference']:.2g}. Three original held-out fixtures plus a Unicode/HTML/punctuation fixture passed the checks. The Python archive includes the runtime dependency pins and instructions. [Deployment archive](sentiment_python_deployment.zip) · [Parity report](deployment/parity.json) · [Browser screenshot](app_screenshot.png) · [Application source](../sentiment_app/app.py)

**Notebook browser archive.** {conversion_summary}
"""
    decisions = f"""## Decision log, team work, and open questions

{table(['Date', 'Decision', 'Rationale'], [
    (date.today().isoformat(), 'Binary sentiment and a primary BiLSTM', 'The data exclude neutral ratings from labeled training, and ordered context is relevant to polarity.'),
    (date.today().isoformat(), 'Preserve the exact split and screen fitting duplicates', 'Retains the official benchmark and removes normalized-text leakage into supervised fitting.'),
    (date.today().isoformat(), 'Keep 512 tokens and reuse Word2Vec rows', 'Training length audit places the 90th percentile at 509 tokens.'),
    (date.today().isoformat(), f'Select {chosen["name"]} on validation', 'Freeze checkpoint and uncertainty rules before test scoring.'),
    (date.today().isoformat(), 'Verify a CPU deployment archive and local WSGI app', 'Python keeps preprocessing identical to training. Public hosting is outside the chosen deployment scope.'),
])}

- **Neutral reviews.** The classifier always computes a binary score. Its uncertainty band can defer a decision, but confident scores can also occur on neutral reviews. The four examples illustrate this distinction.
- **Bag of words.** Reordering tokens preserves a bag-of-words feature vector. It can erase negation scope, role relationships, and statement order. The TextCNN and BiLSTM can use some of this context.
- **Bulgarian reviews.** Collect representative labeled Bulgarian film reviews, define a Bulgarian tokenization and vocabulary pipeline, train or initialize from permitted Bulgarian text, and validate on independent Bulgarian reviews before adapting the UI.
- **Contribution and AI use.** The user provided the project materials, dataset and training specification. Codex implemented preprocessing, training, evaluation, deployment code, the independent writing exercise, and reporting. Verification included split and fingerprint audits, embedding equality, loss curves, checkpoint reload, and model, tokenizer, endpoint and browser parity. Individual human team roles, validation of AI-written review examples, and presenter assignments remain unconfirmed. The supplied reviews are illustrative fictional writeups, so they do not establish which films team members have watched.
- **Presentation.** [15-minute presentation with live-demo notes](sentiment_presentation.pptx) follows the six CRISP-DM phases.
"""
    return [brief, business, data, prep, modeling, evaluation, deployment, decisions], chosen, runs, test


def save_report(parts):
    visuals = {'modeling': '![Validation F1 vs latency](validation_comparison.png)',
               'evaluation': '![Official test confusion matrix](test_confusion_matrix.png)',
               'deployment': '![Application screenshot](app_screenshot.png)'}
    for name in ('average', 'textcnn', 'bilstm'):
        visuals['modeling'] += f'\n\n![{name} model architecture](diagrams/{name}.png)'
    visuals['deployment'] += '\n\n![Selected model architecture](deployment/architecture.png)\n\n![Product data flow](diagrams/product_flow.png)'
    for i, key in ((4, 'modeling'), (5, 'evaluation'), (6, 'deployment')):
        parts[i] += '\n\n' + visuals[key]
    body = markdown.markdown('# IMDb sentiment study\n\n' + '\n\n'.join(parts), extensions=['tables', 'fenced_code'])
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>IMDb sentiment evaluation</title><style>'
            'body{font:16px/1.55 system-ui;max-width:84rem;margin:2.5rem auto;padding:0 1.25rem;color:#20382b}'
            'table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #d5e0d5;'
            'padding:.45rem;text-align:left}th{background:#e5eee3}img{display:block;max-width:100%;height:auto;'
            'margin:1.75rem auto}a{color:#176442}h2{border-top:1px solid #d5e0d5;padding-top:1.25rem}</style>'
            f'<main>{body}</main></html>')
    (OUT / 'evaluation_report.html').write_text(html, encoding='utf-8')


def save_notebook(parts):
    notebook_parts = parts.copy()
    local_names = ['split_audit.json', 'embedding_matrix.npy', 'deployment/preprocessing.json',
                   'deployment/golden_examples.json', 'experiment_expectations.json', 'experiment_comparison.csv',
                   'training_environment.json', 'requirements-training-lock.txt', 'test_predictions.csv',
                   'test_evaluation.json', 'independent_review_results.json', 'model_selection.json',
                   'sentiment_python_deployment.zip', 'deployment/parity.json', 'app_screenshot.png',
                   'tfjs_export_status.json', 'notebook_tfjs_export.zip', 'sentiment_presentation.pptx',
                   'validation_comparison.png', 'test_confusion_matrix.png', 'deployment/architecture.png',
                   'diagrams/product_flow.png', 'diagrams/average.png', 'diagrams/textcnn.png', 'diagrams/bilstm.png']
    for i, part in enumerate(notebook_parts):
        for name in local_names:
            part = part.replace(f']({name})', f'](../sentiment_artifacts/{name})')
        notebook_parts[i] = part
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [md('# IMDb sentiment study — executed project notebook\n\n' + notebook_parts[0]), code(
        'import json\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\n'
        "root = Path.cwd().parent if Path.cwd().name == 'docs' else Path.cwd()\nimport sys\nsys.path.insert(0, str(root))\nartifacts = root / 'sentiment_artifacts'\n"
        "def load_result(name):\n    return json.loads((artifacts / name).read_text(encoding='utf-8'))\n"),
        *[md(part) for part in notebook_parts[1:4]], code(
            "audit = load_result('split_audit.json')\ndisplay(pd.DataFrame(audit['split_statistics']).T)"),
        md(notebook_parts[4]), code(
            "display(pd.read_csv(artifacts / 'experiment_comparison.csv'))\n"
            "expectations = load_result('experiment_expectations.json')\n"
            "for name in expectations:\n    display(Image(filename=artifacts / 'experiments' / name / 'learning_curves.png'))"),
        md(notebook_parts[5]), code(
            "evaluation = load_result('test_evaluation.json')\ndisplay(pd.DataFrame(evaluation['by_rating']).T)\n"
            "examples = load_result('independent_review_results.json')\n"
            "display(pd.DataFrame(examples['examples'])[['tone', 'text', 'label', 'score', 'ui_result']])"),
        md(notebook_parts[6]), code(
            "display(load_result('deployment/parity.json'))\n"
            "display(load_result('browser_verification.json'))"), md(notebook_parts[7])]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    })
    NotebookClient(notebook, timeout=120, resources={'metadata': {'path': str(ROOT)}}).execute()
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count and not any(output.output_type == 'error' for output in cell.outputs)
    nbformat.write(notebook, ROOT / 'docs' / 'sentiment_bilstm_results.ipynb')


def save_deck(chosen, runs, test):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    audit = load('split_audit.json')
    validation = load('model_selection.json')
    demo = load('browser_verification.json')
    examples = load('independent_review_results.json')
    slides = [
        ('Movie review sentiment', '2 min · Business understanding', [
            'English IMDb review text enters a binary sentiment classifier.',
            'A positive-class score supports a second opinion for the writer.',
            'A validation-tuned uncertainty band defers ambiguous inputs.',
            'Adapted success criterion: about 88–90% held-out accuracy.',
        ], None, 'Explain the customer, the cost of a confident wrong label, and the binary scope.'),
        ('Corpus and feature design', '3 min · Data understanding and preparation', [
            f"{audit['split_statistics']['train']['count']:,} fitting reviews, 5,000 validation, 25,000 test.",
            '199 labeled fitting reviews excluded through exact-text duplicate screening.',
            '48,724 learned words plus padding and unknown IDs.',
            '512 tokens with head–tail truncation. Exact Python tokenizer reused at serving time.',
        ], 'diagrams/product_flow.png', 'Explain validation/test text overlap, the shared movie title, and selection safeguards.'),
        ('Three architectures', '2 min · Modeling', [
            'Mean-pooled embedding MLP captures document-level lexical evidence.',
            'Parallel TextCNN kernels capture local phrases.',
            'BiLSTM models token order in both directions.',
            f"Selected checkpoint: {chosen['description']}.",
        ], 'deployment/architecture.png', 'Use the diagram to identify the input, where order is modeled, and the sigmoid output.'),
        ('Validation and initialization', '2 min · Modeling and literature', [
            f"Fine-tuned BiLSTM F1 {runs['bilstm']['validation']['f1']:.4f}",
            f"Random BiLSTM F1 {runs['bilstm_random']['validation']['f1']:.4f}",
            f"Frozen BiLSTM F1 {runs['bilstm_frozen']['validation']['f1']:.4f}",
            'Maas et al. introduced the IMDb dataset. Mikolov et al. described Skip-gram with negative sampling.',
        ], 'validation_comparison.png', 'Describe restored validation checkpoints and the quality/latency trade-off. One seed cannot measure variance.'),
        ('Official test and errors', '3 min · Evaluation', [
            f"Accuracy {pct(test['accuracy'])}, F1 {test['f1']:.4f}, ROC-AUC {test['roc_auc']:.4f}.",
            f"Majority baseline: {pct(test['majority_baseline']['accuracy'])} accuracy.",
            f"{examples['labeled']} labeled original examples scored {pct(examples['labeled_accuracy'])}; {examples['neutral']} neutral examples were assessed qualitatively.",
            f"The deployed policy was decisive on {pct(validation['confidence']['selected_rules']['coverage'])} of validation reviews.",
        ], 'test_confusion_matrix.png', 'Use the report’s highest-confidence examples to discuss mixed signals, negation and label discordance.'),
        ('Live application walkthrough', '3 min · Local deployment', [
            'Open http://127.0.0.1:8080/ on the demonstration host.',
            'Paste a clearly positive or negative review and analyze it.',
            'Try a short input, then show an uncertain example from the report.',
            f"Browser verification ran {demo['endpoint_checks']} recorded checks. Open About the model to view the architecture.",
        ], 'app_screenshot.png', 'Start the WSGI server before presenting. Point out that the browser sends raw text and the server applies the exact tokenizer.'),
    ]
    for index, (title, timing, bullets, graphic, notes) in enumerate(slides, 1):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string('F5F6EF')
        accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(.16))
        accent.fill.solid()
        accent.fill.fore_color.rgb = RGBColor.from_string('255445')
        accent.line.fill.background()
        for content, x, y, w, h, font_size in ((title, .62, .60, 12, .75, 38), (timing, .65, 1.46, 11, .38, 17)):
            text = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame.paragraphs[0]
            text.text = content
            text.font.size = Pt(font_size)
            text.font.color.rgb = RGBColor.from_string('255445')
        body = slide.shapes.add_textbox(Inches(.70), Inches(2.12), Inches(6.6 if graphic else 11.6), Inches(4.5)).text_frame
        body.word_wrap = True
        for i, item in enumerate(bullets):
            paragraph = body.paragraphs[0] if i == 0 else body.add_paragraph()
            paragraph.text = item
            paragraph.font.size = Pt(19 if graphic else 25)
            paragraph.space_after = Pt(19)
            paragraph.font.color.rgb = RGBColor.from_string('27392D')
        if graphic:
            from PIL import Image

            path = OUT / graphic
            with Image.open(path) as image:
                ratio = image.width / image.height
            width = min(5.1, 4.65 * ratio)
            slide.shapes.add_picture(str(path), Inches(7.6 + (5.1 - width) / 2), Inches(2.1), width=Inches(width))
        footer = slide.shapes.add_textbox(Inches(.65), Inches(7.01), Inches(8), Inches(.3)).text_frame.paragraphs[0]
        footer.text = f'IMDb sentiment study  /  {index} of {len(slides)}'
        footer.font.size = Pt(11)
        footer.font.color.rgb = RGBColor.from_string('526257')
        slide.notes_slide.notes_text_frame.text = notes
    deck.save(OUT / 'sentiment_presentation.pptx')


def main():
    parts, chosen, runs, test = findings()
    save_deck(chosen, runs, test)
    save_report(parts)
    save_notebook(parts)
    print('Wrote evaluation_report.html, executed sentiment_bilstm_results.ipynb and sentiment_presentation.pptx')


if __name__ == '__main__':
    main()
