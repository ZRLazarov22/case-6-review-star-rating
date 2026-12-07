import json
from pathlib import Path

import markdown
import nbformat
from nbclient import NotebookClient
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from docs.report_sentiment import table

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'rating_artifacts'
URL = 'http://127.0.0.1:8081/'


def load(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def render_findings():
    audit = load('rating_split_audit.json')
    eda = load('rating_exploration.json')
    selection = load('rating_selection.json')
    test = load('rating_test_metrics.json')
    research = load('ordinal_loss_research.json')
    policy = selection['uncertainty']
    selected = selection['selected']
    protocol = load('training_protocol.json')
    export = load('rating_tfjs_status.json')
    parity = load('deployment/parity.json')
    browser = load('rating_browser_verification.json')
    errors = load('rating_worst_errors_raw.json')
    notes = json.loads((ROOT / 'docs' / 'rating_error_notes.json').read_text(encoding='utf-8'))
    assert set(notes) == {row['path'] for row in errors}
    counts = audit['stats']
    nfit = sum(counts['train']['counts'].values())
    objective = 'met' if test['success'] else 'missed'
    intro = (f"The final **{selected['description']}**, seed **{selected['seed']}**, achieved **{test['mae']:.4f} stars MAE**, "
             f"**{test['rmse']:.4f} stars RMSE**, and **{test['within_one']:.2%} within one star** on all 25,000 official test reviews. "
             f"It **{objective}** the client’s strict goal of MAE below 2. Validation determined the deployed model and uncertainty policy. "
             f"The user deferred the separately authored review set and requested local deployment and archives.")
    business = """## 1. Business understanding

The customer is a movie platform whose contributors may write a review without choosing a rating. Given English movie-review text, the app suggests one integer star rating from 1 to 10 and lets the contributor override it. The benchmark uses integer MAE under 2 stars because a one-star disagreement is less costly than a reversal across the scale. RMSE and the rate of four-star errors make the cost of large mistakes visible.

The alternatives were direct bounded regression and an ordered distribution over observed stars. A distribution can attach a diagnostic to the suggestion. An expected-value decoder follows the course notebook. Under absolute loss the conditional median is theoretically optimal, so expected-value and regression models compete using the same actual validation MAE.

**Open question and next phase.** Confirm which labels the dataset supports and whether a suggestion can misrepresent mixed or neutral text. **Team owner.** Assignment pending.
"""
    rating_table = table(['Stars', 'Fitting', 'Validation', 'P10', 'P25', 'Median', 'P75', 'P90'], [
        (r, counts['train']['counts'][str(r)], counts['validation']['counts'][str(r)],
         *[f'{x:g}' for x in eda['quantiles'][str(r)].values()]) if str(r) in eda['quantiles']
        else (r, 0, 0, '—', '—', '—', '—', '—') for r in range(1, 11)
    ])
    examples = table(['Stars', 'Training review', 'Excerpt'], [
        (r, f"`{eda['examples'][r]['path']}`", eda['examples'][r]['excerpt'])
        for r in sorted(eda['examples'], key=int)])
    markers = table(['Fitting stars', 'Distinctive words', 'Distinctive bigrams'], [
        (band, ', '.join(words['words']), ', '.join(words['bigrams'])) for band, words in eda['markers'].items()])
    data = f"""## 2. Data understanding

The manifest has 20,000 original fitting reviews, 5,000 validation reviews and 25,000 official test reviews. The 50,000 unlabeled reviews were available only to Word2Vec. Filename ratings were checked against positive and negative folder membership. Counts include 5 and 6 explicitly. The unlabeled rating field is a placeholder.

{rating_table}

![Rating frequencies](figures/rating_frequency.png)

![Fitting lengths by rating](figures/rating_lengths.png)

The examples are near the median token length within each observed fitting rating. The saved relative IDs point to the full examples in the dataset.

{examples}

{markers}

Markers use smoothed, standardized log odds on training document frequencies with minimum support. Seven-star reviews show hedges such as “a bit” and contrast words such as “but”. Ten-star reviews more often use enthusiastic judgments such as “the best”, “ever seen” and “favorite”. Movie and author effects may also contribute to these associations.

**Open question and next phase.** A predicted 5 or 6 can arise from an intermediate score or mixed evidence. A genuine neutral evaluation requires human-authored, reliably labeled neutral reviews. Freeze the shared tokenizer and transformations before modeling. **Team owner.** Assignment pending.
"""
    removals = audit['exclusion_counts']
    overlaps = audit['movie_overlap_counts']
    features = table(['Feature', 'Source and transformation', 'Rationale and application parity'], [
        ('Review tokens', 'Raw text → HTML unescape and tag stripping, Unicode NFKC, apostrophes, lowercase, whitespace, sentence splitting and tokenization',
         'Use the exact Word2Vec tokenizer. Contractions, negation words, punctuation and sequence order survive tokenization.'),
        ('Float32 token IDs', '48,724 learned words in KeyedVectors index order plus PAD=0 and UNK=1',
         'Shared lookup, keep the first 256 and final 256 IDs for long reviews, right-pad with zero to 512. Validate values and bounds.'),
        ('Embedding and pooling', '128-d trainable lookup initialized from the original Skip-gram matrix, masked mean over retained tokens',
         'One independent matrix per run. Keras excludes PAD positions from the mean. Input validation handles empty requests before inference.'),
        ('TF-IDF', 'Training-only unigrams and adjacent bigrams, min_df=3, 20,000 features. Sublinear TF, smoothed IDF and L2 normalization',
         'Preserves local two-token order. Serve via saved feature order and IDF, verified against 30 fitted-vectorizer rows. Train with CSR features densified only within batches.'),
    ])
    prep = f"""## 3. Data preparation

{nfit:,} fitting reviews remained after removing {removals.get('held_out_overlap', 0)} held-out text matches and {removals.get('duplicate', 0)} within-training duplicates. Conflicting-rating candidate groups after held-out removal numbered {len(audit['conflicting_rating_groups'])}. The Word2Vec corpus prioritized labeled records over unlabeled duplicates and contains {audit['word2vec_accepted']:,} reviews. The rating experiment rechecked fingerprints and verified the embedding matrix exactly against the saved vectors. URL metadata supplied audit IDs only.

Validation shares {overlaps['train/validation']:,} titles with fitting. The supplied train/test partition contains {overlaps['train/test']} overlapping title in its URL metadata. Validation and test share {audit['overlap_unique_fingerprints']} normalized fingerprints. The audit also counted {audit['within_heldout_duplicate_counts']['validation']} additional copies within validation and {audit['within_heldout_duplicate_counts']['test']} within test. All official rows remain in the benchmark and sensitivity metrics quantify the cross-split overlaps. [Split manifests, exclusions, source checksums and overlap IDs](rating_split_audit.json).

{features}

Full-length fitting OOV was {counts['train']['oov_fraction']:.2%}. Head-tail truncation affects {counts['train']['truncated_fraction']:.2%} of fitting reviews. The original matrix is 48,726 × 128 float32 values, with zero padding and seeded normal initialization for UNK. No augmentation, class reweighting, external pretrained weights or IMDb precomputed statistics were used.

**Open question and next phase.** Averaging discards the order after encoding. TF-IDF bigrams keep local adjacency, while both designs can miss longer negation and contrasts. Compare all models on the same split. **Team owner.** Assignment pending.
"""
    experiment_table = table(['ID', 'Model', 'MAE ± seed SD', 'RMSE', 'Within 1', 'Parameters', 'Keras MiB',
                              'Inference median / p95 ms', 'Preprocess median / p95 ms', 'Fit seconds'], [
        (r['name'], r['description'], f"{r['mae']:.4f} ± {r['mae_sd']:.4f}", f"{r['rmse']:.4f}",
         f"{r['within_one']:.2%}", f"{int(r['parameters']):,}", f"{r['bytes']/2**20:.2f}",
         f"{r['predict_median_ms']:.3f} / {r['predict_p95_ms']:.3f}",
         f"{r['preprocessing_median_ms']:.3f} / {r['preprocessing_p95_ms']:.3f}",
         f"{r['train_seconds']:.1f}") for r in sorted(selection['architectures'], key=lambda row: row['mae'])])
    val_baselines = table(['Validation constant', 'Stars', 'Continuous MAE', 'Integer MAE'], [
        (name.replace('_', ' '), f"{row['constant']:.4f}", f"{row['continuous_mae']:.4f}", f"{row['mae']:.4f}")
        for name, row in selection['validation_baselines'].items()])
    candidates = [r for r in selection['architectures'] if r['name'] in selection['tie_break_pool']]
    timing_text = ', '.join(f"{r['name']} {r['predict_median_across_seeds_ms']:.4f} ms"
                            for r in sorted(candidates, key=lambda row: row['predict_median_across_seeds_ms']))
    expectations = '\n'.join(f'- **{i}** · {spec[1]}' for i, spec in protocol['models'].items())
    configs = '\n'.join(f'- [{i} seed 42 model.summary()](experiments/{i}_42/model_summary.txt)' for i in 'ABCDE')
    env = protocol['environment']
    modeling = f"""## 4. Modeling

{val_baselines}

Prior expectations were logged before fitting each model and seed.

{expectations}

{experiment_table}

The table averages three independent seeds. Timings are means of per-run summaries over the same 100 warmed-up, single-review calls on an Intel Core i9-13900H CPU. Checkpoints were interleaved to reduce sensitivity to changes in CPU speed across runs. The tie-break uses the median of seed-level inference medians. The selection rule was fixed before training. {selection['selection_rule']} The eligible models had very close measured timings, with {timing_text}. This timing order may vary across repetitions or hosts. The deployed checkpoint was epoch {selected['best_epoch']} of {selected['name']} seed {selected['seed']}, validation MAE {selected['mae']:.4f}. Validation reviews were never added to fitting. [Interleaved latency measurements](rating_latency_interleaved.json).

All 15 runs used Adam at 3e-4, gradient clip norm 1, batch size 64, at most 30 epochs, early-stopping patience 5 and LR reduction at patience 2. The validation decoding callback ran before checkpointing, stopping and LR scheduling. Reloaded weights reproduced the logged minimum. B and C used CE plus 0.5 times cumulative rating-distance normalized by 9. The 4-to-7 transition is weighted by 3. D isolates bounded MAE regression and E isolates ordinary cross-entropy, with paired initial weights for B and E. Runs used Python {env['python']}, TensorFlow {env['tensorflow']} and Keras {env['keras']} on WSL with the RTX 4060 Laptop GPU. Before model fitting, a dependency-inventory command failed in the pip-free environment. Reading installed package metadata resolved it. [Training protocol](training_protocol.json) · [Dependency lock](requirements-training-lock.txt) · [All 15 experiments](rating_experiments.csv).

{configs}

![Validation error versus parameters, size and CPU latency](figures/validation_tradeoffs.png)

![Training and validation curves by experiment and seed](figures/learning_curves.png)

{chr(10).join(f'![Architecture {i}](figures/architecture_{i}.png)' for i in 'ABC')}

Maas et al. introduced this IMDb corpus with polarized labels. Their document-polarity models predict a positive or negative label using learned word representations. The evaluation reports classification accuracy. This project uses self-trained Skip-gram vectors and suggests stars, so its ordered-error benchmark has a different target and unit. [Maas et al. 2011, sections 3 and 4](https://aclanthology.org/P11-1015.pdf).

**Open question and next phase.** Lock architecture, weights and decoding before evaluating the official rating benchmark. **Team owner.** Assignment pending.
"""
    metric_table = table(['Official test metric', 'Value'], [
        ('Integer MAE', f"{test['mae']:.4f}"), ('Integer RMSE', f"{test['rmse']:.4f}"),
        ('Within one star', f"{test['within_one']:.2%}"), ('Exact rating', f"{test['exact_accuracy']:.2%}"),
        ('At least four stars off', f"{test['large_error_rate']:.2%}"),
        ('Continuous MAE / RMSE', f"{test['continuous_mae']:.4f} / {test['continuous_rmse']:.4f}"),
        ('Empty input fallbacks', test['empty_reviews']), ('Raw OOV fraction', f"{test['test_oov_fraction']:.2%}"),
        ('Above the 512-token embedding limit', f"{test['test_truncated_fraction']:.2%}"),
        ('True 1–4 → suggested 7–10', test['cross_polarity']['true_1_to_4_predicted_7_to_10']),
        ('True 7–10 → suggested 1–4', test['cross_polarity']['true_7_to_10_predicted_1_to_4']),
    ])
    test_by_rating = table(['Stars', 'True support', 'Suggested count', 'MAE for true stars'], [
        (r, row['support'], row['predicted'], f"{row['mae']:.4f}" if row['mae'] is not None else '—')
        for r, row in test['per_rating'].items()])
    test_baselines = table(['Training-only constant', 'Stars', 'Continuous MAE', 'Integer MAE'], [
        (name.replace('_', ' '), f"{row['constant']:.4f}", f"{row['continuous_mae']:.4f}", f"{row['mae']:.4f}")
        for name, row in test['train_mean_and_median_baselines'].items()])
    research_table = table(['Seed', 'B MAE', 'E MAE', 'B minus E MAE', 'B ≥4 stars off', 'E ≥4 stars off'], [
        (r['seed'], f"{r['B_mae']:.4f}", f"{r['E_mae']:.4f}", f"{r['mae_difference']:+.4f}",
         f"{r['B_large']:.2%}", f"{r['E_large']:.2%}") for r in research['paired_seeds']])
    diff, big_diff = research['mae_difference'], research['large_error_difference']
    directions = []
    for metric, key in [('MAE', 'mae_difference'), ('large-error rate', 'large_error_difference')]:
        values = [row[key] for row in research['paired_seeds']]
        improved, worse = sum(x < 0 for x in values), sum(x > 0 for x in values)
        directions.append(f'{metric} was lower in {improved} of 3 paired runs and higher in {worse}.')
    worst = table(['Test review', 'True → suggested', 'Error', 'Tokens / OOV', 'Reading notes'], [
        (f"`{row['path']}`", f"{row['rating']} → {row['predicted']}", row['error'],
         f"{row['tokens']} / {row['unknown']}" + (' · truncated' if row['truncated'] else ''), notes[row['path']])
        for row in errors])
    sensitivity = table(['Sensitivity cohort', 'Reviews', 'MAE'], [
        (name.replace('_', ' '), row['count'], f"{row['mae']:.4f}") for name, row in test['overlap_sensitivity'].items()])
    evaluation = f"""## 5. Evaluation

The primary integer benchmark scored all 25,000 official reviews after the validation lock. This IMDb split had previously been scored for binary sentiment. It is a fixed benchmark for rating and has no independent prospective or 5/6-star evaluation.

{metric_table}

{test_baselines}

{test_by_rating}

![10 × 10 true-versus-suggested matrix](figures/rating_confusion_matrix.png)

{sensitivity}

### Does ordinal loss reduce MAE and large errors?

{research_table}

Across the three paired seeds, the mean B-minus-E difference was {diff['mean']:+.4f} stars MAE with seed SD {diff['sample_sd']:.4f}. The mean four-star-error difference was {big_diff['mean']*100:+.2f} percentage points with seed SD {big_diff['sample_sd']*100:.2f}. {' '.join(directions)} The large-error effect was inconsistent across seeds. The evidence is limited to this split and three seeds. [Per-seed comparisons and initial-weight hashes](ordinal_loss_research.json).

### Ten largest errors

Ties follow official manifest order. All ten reviews in this table were rated 10 and received a suggestion of 1. One was truncated. The readings frequently show strong criticism aimed at plot events, other viewers or a different title. The categories are qualitative interpretations of the raw reviews and input statistics.

{worst}

**Independent review set.** Deferred at the user’s request in favor of the supplied official test set. As a result, team-authored per-review errors and neutral MAE remain unmeasured. [Full predictions](rating_predictions.csv) · [Metrics](rating_test_metrics.json).

**Open question and next phase.** To assess neutral suggestions, collect ratings before any prediction and evaluate a separate review set covering every star. Bulgarian would require appropriately labeled Bulgarian reviews, a tokenizer and vocabulary suited to that language, new from-scratch embeddings and an independent evaluation. **Team owner.** Assignment pending.
"""
    if policy['kind'] == 'within_one_mass':
        reliability = table(['Mass band', 'Validation reviews', 'Mean mass', 'Observed within one'], [
            (f"{b['low']:.1f}–{b['high']:.1f}", b['count'], f"{b['average_mass']:.2%}",
             f"{b['observed_within_one']:.2%}") for b in policy['reliability_bins']])
        uncertainty = (f"The app shows within-one probability mass as a descriptive score. A warning appears below "
                       f"{policy['low_confidence_threshold']:.0%}; {policy['warning_fraction_among_eligible']:.2%} of valid "
                       f"validation inputs fell below it.\n\n{reliability}")
    else:
        uncertainty = (f"The app shows an approximate interval using the validation {policy['quantile']:.0%} quantile "
                       f"of absolute continuous residuals ({policy['absolute_error_radius']:.3f} stars). Clipped interval "
                       f"coverage on eligible validation reviews was {policy['observed_interval_coverage']:.2%}. "
                       "This global interval summarizes validation errors. The interface flags spans over two stars.")
    deployment = f"""## 6. Deployment

The local Python Flask app loads the Keras model once and processes raw English review text through the shared tokenizer. At validation lock, 5 raw tokens, at least one word and at most 50% raw OOV gave {policy['input_coverage']:.2%} input coverage. Official test coverage for the same quality rules was {test['quality_policy']['coverage']:.2%}. The app limits both text length and request size and accepts a JSON object with a review string at `POST /predict`. It returns the integer suggestion and a continuous score. The result screen lets the user override the suggestion and displays the training gap at 5 and 6 stars.

{uncertainty}

{browser['invalid_request_checks']} malformed or low-quality request checks and {browser['raw_review_parity_checks']} raw review parity checks ran in Edge. The largest score difference between Flask and the cached fixture results was {browser['max_flask_score_difference']:.2g}. The Keras and SavedModel verification used absolute tolerance {parity['tolerance']:.0e}. A validation-only export dry run exposed a list-wrapped Keras serving signature. The notebook helper now supplies one explicit float32 tensor signature and generates the Python formats and sharded graph. TensorFlow.js {export['tfjs_version']} CPU matched {export['fixture_count']} examples with maximum output difference {export['max_difference']:.2g} and identical displayed ratings.

[Local app]({URL}) · [Repository remote](https://github.com/ZRLazarov22/case-6-review-star-rating) · [Python deployment archive](rating_python_deployment.zip) · [Notebook/TensorFlow.js export](review_star_rating.zip) · [Preprocessing](rating_preprocessing.json) · [Verification](rating_browser_verification.json) · [Versioned checksums](deployment/checksums.json)

![Product data flow](figures/product_flow.png)

![Deployed architecture](deployment/architecture.png)

![Local desktop app](rating_app_screenshot.png)

[About the model screenshot](rating_app_about.png) · [Mobile screenshot](rating_app_mobile.png)

To run from an extracted Python archive, install its locked dependencies and run `waitress-serve --listen=127.0.0.1:8081 --call app:create_app`. To retrain, reapply the frozen split and duplicate-screening protocol, fit on training only, then compare validation MAE and latency before locking a replacement. Preserve model and preprocessing checksums together and rerun archive parity and app checks for each replacement.

**Open question and follow-up.** Public hosting and team-written diagnostics are outside this run’s agreed scope. **Team owner.** Assignment pending.
"""
    log = f"""## Decisions, team contributions and presentation

| Date (Europe/Sofia) | Decision |
| --- | --- |
| 2026-12-07 | Retained the original Word2Vec manifests, checked exact rating consistency and reserved all official examples for locked evaluation. |
| 2026-12-07 | Fixed three seeds, validation integer MAE, decoding and the under-0.01-star latency tie-break before training. |
| 2026-12-07 | User chose official IMDb evaluation for now and local deployment with archives. |
| 2026-12-07 | Locked {selected['name']} seed {selected['seed']} using validation results before rating test inference. |

Team names, student IDs, individual phase responsibilities and presentation speakers were unavailable. The user set scope. Codex assisted with implementation, execution, interpretation, documentation and export. Verification artifacts include the split and initialization hashes, raw predictions, validation curves, archive checksums, and Flask and TensorFlow.js parity runs.

[Presentation and speaker notes](rating_presentation.pptx) · [Executed notebook](../docs/imdb_star_rating_results.ipynb).
"""
    return [intro, business, data, prep, modeling, evaluation, deployment, log], selection, test


def save_report(parts):
    body = markdown.markdown('# IMDb star-rating study\n\n' + '\n\n'.join(parts), extensions=['tables', 'fenced_code'])
    style = ('body{font:16px/1.6 system-ui;color:#29232a;background:#fffdfa;max-width:79rem;margin:2.5rem auto;padding:0 1.2rem}'
             'h1,h2{color:#663123}table{border-collapse:collapse;font-size:.92rem;margin:1rem 0}th,td{border:1px solid #d7ccc4;'
             'padding:.44rem;text-align:left}th{background:#f4ede7}img{display:block;max-width:100%;height:auto;margin:1.55rem 0}'
             'a{color:#663123}h2{border-top:1px solid #d7ccc4;padding-top:1.15rem}')
    (OUT / 'rating_evaluation_report.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
        f' initial-scale=1"><title>IMDb star-rating evaluation</title><style>{style}</style><main>{body}</main></html>',
        encoding='utf-8')


def save_notebook(parts):
    import re

    def notebook_text(part):
        return re.sub(r'\]\(([^):]+)\)', lambda m: '](' + (
            m[1][8:] if m[1].startswith('../docs/') else '../rating_artifacts/' + m[1]) + ')', part)

    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    content = [notebook_text(part) for part in parts]
    cells = [
        md('# IMDb 1–10 star-rating study\n\n' + content[0]),
        code("import json\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\n"
             "from IPython.display import display, Image\n"
             "root = Path.cwd().parent if Path.cwd().name == 'docs' else Path.cwd()\nimport sys\nsys.path.insert(0, str(root))\nartifacts = root / 'rating_artifacts'\n"
             "def load(name):\n    return json.loads((artifacts / name).read_text(encoding='utf-8'))"),
        md(content[1]), md(content[2]),
        code("audit = load('rating_split_audit.json')\n"
             "display(pd.DataFrame({name: row['counts'] for name, row in audit['stats'].items()}))\n"
             "display(Image(filename=artifacts / 'figures/rating_lengths.png'))\n"
             "examples = load('rating_exploration.json')['examples']\n"
             "for rating, item in sorted(examples.items(), key=lambda row: int(row[0])):\n"
             "    print(f\"{rating} stars · {item['path']}\")\n"
             "    print((root / 'dataset' / item['path']).read_text(encoding='utf-8'), end='\\n\\n')"),
        md(content[3]), md(content[4]),
        code("experiments = pd.read_csv(artifacts / 'rating_experiments.csv')\n"
             "display(experiments[['name', 'seed', 'mae', 'rmse', 'within_one', 'epochs', 'best_epoch', "
             "'parameters', 'predict_median_ms', 'preprocessing_median_ms']])\n"
             "selected = load('rating_selection.json')['selected']\n"
             "print((artifacts / selected['checkpoint']).with_name('model_summary.txt').read_text(encoding='utf-8'))"),
        md(content[5]),
        code("test = load('rating_test_metrics.json')\n"
             "display(pd.DataFrame(test['per_rating']).T)\n"
             "display(pd.DataFrame(load('ordinal_loss_research.json')['paired_seeds']).drop(columns='initial_weights_sha256'))\n"
             "display(Image(filename=artifacts / 'figures/rating_confusion_matrix.png'))"),
        md(content[6]),
        code("import tensorflow as tf\n"
             "tf.config.set_visible_devices([], 'GPU')\n"
             "from rating_app.inference import RatingPredictor\n\n"
             "predictor = RatingPredictor(artifacts / 'deployment')\n"
             "def app_logic(raw_input):\n    return predictor.predict(raw_input)\n\n"
             "fixtures = load('rating_preprocessing.json')['golden_examples']\n"
             "replayed = [app_logic(row['raw_review']) for row in fixtures]\n"
             "assert [row['suggested_stars'] for row in replayed] == [row['displayed_stars'] for row in fixtures]\n"
             "np.testing.assert_allclose([r['continuous_score'] for r in replayed], "
             "[r['continuous_score'] for r in fixtures], atol=1e-5, rtol=0)\n"
             "display(pd.DataFrame(replayed)[['suggested_stars', 'continuous_score', 'warning']])"),
        md(content[7]),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}})
    # The reporting process launches its configured Python environment as the notebook kernel.
    NotebookClient(notebook, timeout=120, resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.validate(notebook)
    assert all(c.execution_count and all(o.output_type != 'error' for o in c.outputs)
               for c in notebook.cells if c.cell_type == 'code')
    nbformat.write(notebook, ROOT / 'docs' / 'imdb_star_rating_results.ipynb')


def save_deck(selection, test):
    from PIL import Image

    selected = selection['selected']
    rows = sorted(selection['architectures'], key=lambda row: row['mae'])
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    slides = [
        ('Suggesting 1–10 movie-review stars', '2 minutes · Business goal',
         ['English text goes in. The reviewer gets an integer rating suggestion and can override it.',
          'Success means mean absolute error below two stars on the official test benchmark.',
          'A large reversal carries more cost than a one-star mistake.'],
         None, 'Explain the rating workflow and why MAE is the primary product metric.'),
        ('The missing middle', '2 minutes · Data and leakage',
         ['IMDb contains labels 1–4 and 7–10. The expected-value or regression decoder can suggest all ten ratings.',
          '19,801 reviews fit the models. 5,000 selected the checkpoint. 25,000 scored the locked benchmark.',
          'Duplicate filtering and the original Word2Vec split protect fitting from exact held-out text.'],
         'figures/rating_frequency.png', 'Explain missing neutral labels and the supplied title/fingerprint overlaps.'),
        ('Five model configurations', '3 minutes · Modeling',
         ['A uses training-only TF-IDF and scalar regression.',
          'B and C use trainable Word2Vec averages and ordinal loss. C adds a residual block.',
          'D tests scalar Word2Vec regression. E replaces ordinal loss with plain CE. Each used three seeds.'],
         'deployment/architecture.png', 'Trace the final input, hidden layer and output. Mention masking and the three-star gap.'),
        ('Validation decides the checkpoint', '2 minutes · Model comparison',
         [*(f"{row['name']} validation MAE {row['mae']:.4f} ± {row['mae_sd']:.4f}" for row in rows),
          f"Selected {selected['name']} seed {selected['seed']} after the predeclared latency tie-break rule."],
         'figures/validation_tradeoffs.png', 'Explain the under-0.01-star tie-break and paired B/E findings.'),
        ('Official benchmark results', '3 minutes · Evaluation',
         [f"MAE {test['mae']:.4f} stars · RMSE {test['rmse']:.4f} stars",
          f"{test['within_one']:.2%} within one star · {test['exact_accuracy']:.2%} exact",
          'Inspect large errors and note that IMDb has no true 5- or 6-star cases here.',
          'The team-authored neutral diagnostic is deferred.'],
         'figures/rating_confusion_matrix.png', 'Point out zero-support rows and refer to review-level errors in the report.'),
        ('Try the rating assistant', '3 minutes · Local deployment',
         [URL, 'Paste a review and show the suggestion, uncertainty and user override.',
          'Try a very short review. Open About the model.',
          'The Python app archive and notebook TensorFlow.js graph both passed export parity.'],
         'rating_app_screenshot.png', 'Launch Waitress before the presentation. Demonstrate override and the neutral-data limitation.'),
    ]
    for index, (title, timing, bullets, graphic, notes) in enumerate(slides, 1):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string('FFF9F2')
        for content, x, y, w, h, size in [
            (title, .65, .48, 12, .8, 34), (timing, .68, 1.36, 11, .38, 17),
            (f'IMDb star-rating study   /   {index} of {len(slides)}', .68, 7.0, 10, .28, 11),
        ]:
            p = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame.paragraphs[0]
            p.text = content
            p.font.size = Pt(size)
            p.font.color.rgb = RGBColor.from_string('663123')
        frame = slide.shapes.add_textbox(Inches(.68), Inches(2.0), Inches(6.6 if graphic else 11.6), Inches(4.5)).text_frame
        frame.word_wrap = True
        for i, bullet in enumerate(bullets):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = bullet
            p.font.size = Pt(19 if graphic else 25)
            p.space_after = Pt(14)
        if graphic:
            path = OUT / graphic
            with Image.open(path) as image:
                ratio = image.width / image.height
            width = min(5.15, 4.7 * ratio)
            slide.shapes.add_picture(str(path), Inches(7.55 + (5.15 - width) / 2), Inches(1.95), width=Inches(width))
        slide.notes_slide.notes_text_frame.text = notes
    deck.save(OUT / 'rating_presentation.pptx')


if __name__ == '__main__':
    parts, selection, metrics = render_findings()
    save_deck(selection, metrics)
    save_report(parts)
    save_notebook(parts)
