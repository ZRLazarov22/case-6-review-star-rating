import shutil
import keras
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from training.train_ratings import EXPERIMENTS, OUT, SEEDS, configure_tensorflow, load_split, read_json

FIGURES = OUT / 'figures'
COLORS = ['#9b523a', '#325c65', '#346d4b', '#514a75', '#aa7942']


def save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches='tight', facecolor='#fffdfa')
    plt.close(fig)


def data_figures():
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, val = [load_split(split) for split in ('train', 'validation')]
    fig, axis = plt.subplots(figsize=(8, 4))
    stars = np.arange(1, 11)
    for offset, (split, title) in enumerate(((train, 'Fitting'), (val, 'Validation'))):
        axis.bar(stars + offset * .34 - .17, np.bincount(split['ratings'], minlength=11)[1:],
                 label=title, width=.33, color=COLORS[offset])
    axis.set(title='Observed stars before model selection', xlabel='IMDb rating', ylabel='Reviews', xticks=stars)
    axis.legend(frameon=False)
    save(fig, FIGURES / 'rating_frequency.png')
    fig, axis = plt.subplots(figsize=(8, 4))
    arrays = [train['stats'][train['ratings'] == r, 0] for r in stars if r not in (5, 6)]
    axis.boxplot(arrays, positions=[r for r in stars if r not in (5, 6)],
                 showfliers=False, whis=(10, 90), widths=.55)
    axis.axhline(512, color=COLORS[0], ls='--', label='512-token input length')
    axis.set(title='Fitting review length by stars · whiskers show p10–p90', xlabel='IMDb rating',
             ylabel='Raw tokens', xticks=stars, xlim=(.5, 10.5))
    axis.legend(frameon=False)
    save(fig, FIGURES / 'rating_lengths.png')


def architecture_figure(model, path):
    layers = model.layers
    names = {layer.name: layer for layer in layers}
    shapes = {}
    upstream = {}
    for layer in layers:
        shapes[layer.name] = ' × '.join(str(d) for d in layer.output.shape[1:])
        if isinstance(layer, keras.layers.InputLayer):
            upstream[layer.name] = []
            continue
        # Restrict edges to data layers. Keras propagates the Boolean padding mask separately.
        upstream[layer.name] = [tensor._keras_history.operation.name for tensor in layer._inbound_nodes[0].input_tensors
                                if tensor._keras_history.operation.name in names]
    assert sum(layer.count_params() for layer in layers) == model.count_params()
    labels = {}
    for layer in layers:
        label = type(layer).__name__
        if isinstance(layer, (keras.layers.Dense, keras.layers.Activation)):
            label += f' · {keras.activations.serialize(layer.activation)}'
        if isinstance(layer, (keras.layers.Dropout, keras.layers.SpatialDropout1D)):
            label += f' · {layer.rate:.1f}'
        if layer.name == 'masked_mean':
            label = 'Masked global average'
        if layer.name == 'word2vec':
            label = 'Trainable Word2Vec · mask ID 0'
        if isinstance(layer, keras.layers.InputLayer):
            label = f'Float32 input · {layer.name}'
        if isinstance(layer, keras.layers.Rescaling):
            label = 'Rescale sigmoid · 1 to 10'
        labels[layer.name] = label
    fig, ax = plt.subplots(figsize=(7, len(layers) * .67 + 1))
    ax.set(xlim=(0, 1), ylim=(0, len(layers) + .4))
    ax.axis('off')
    mermaid = ['flowchart TD']
    yy = {layer.name: len(layers) - i - .3 for i, layer in enumerate(layers)}
    for layer in layers:
        name, y = layer.name, yy[layer.name]
        text = f'{shapes[name]}  ·  {layer.count_params():,} parameters'
        ax.add_patch(FancyBboxPatch((.19, y - .27), .62, .54, boxstyle='round,pad=.02',
                                    facecolor='#f4ede7', edgecolor='#a08071'))
        ax.text(.5, y + .09, labels[name], ha='center', va='center', fontsize=10)
        ax.text(.5, y - .12, text, ha='center', va='center', fontsize=8, color='#5b514a')
        mermaid.append(f'  {name}["{labels[name]}<br/>{text}"]')
        for parent in upstream[name]:
            if yy[parent] - y <= 1.01:
                ax.annotate('', (.5, y + .29), (.5, yy[parent] - .29),
                            arrowprops={'arrowstyle': '->', 'color': '#885946'})
            else:
                ax.plot([.83, .91, .91], [yy[parent], yy[parent], y], color='#885946', lw=1.1)
                ax.annotate('', (.83, y), (.91, y), arrowprops={'arrowstyle': '->', 'color': '#885946'})
            mermaid.append(f'  {parent} --> {name}')
    ax.text(.5, .15, f'{model.count_params():,} total parameters · shapes exclude batch', ha='center', fontsize=9)
    save(fig, path.with_suffix('.png'))
    path.with_suffix('.mmd').write_text('\n'.join(mermaid) + '\n', encoding='utf-8')


def compare_figures(selection, metrics):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    points = selection['architectures']
    for color, row in zip(COLORS, points):
        for ax, x in zip(axes, (row['parameters'] / 1e6, row['bytes'] / 2**20, row['predict_median_across_seeds_ms'])):
            ax.errorbar(x, row['mae'], yerr=row['mae_sd'], fmt='o', capsize=3, color=color, label=row['name'])
    for ax, label in zip(axes, ('Parameters (millions)', 'Keras size (MiB)', 'CPU inference median (ms)')):
        ax.set(xlabel=label, ylabel='Validation integer MAE')
        ax.grid(alpha=.22)
    axes[-1].legend(frameon=False, loc='upper left', ncol=2)
    fig.tight_layout()
    save(fig, FIGURES / 'validation_tradeoffs.png')
    fig, axes = plt.subplots(5, 3, figsize=(12, 13))
    for i, (name, description) in enumerate(EXPERIMENTS.items()):
        for seed, color in zip(SEEDS, COLORS):
            h = pd.read_csv(OUT / 'experiments' / f'{name}_{seed}' / 'history.csv')
            h.index += 1
            axes[i, 0].plot(h.index, h['loss'], color=color, alpha=.45)
            axes[i, 0].plot(h.index, h['val_loss'], color=color, ls='--', label=str(seed))
            axes[i, 1].plot(h.index, h['val_star_mae'], color=color)
            axes[i, 1].plot(h.index, h['val_continuous_mae'], color=color, ls='--')
            axes[i, 2].plot(h.index, h['val_star_rmse'], color=color)
            axes[i, 2].plot(h.index, h['val_continuous_rmse'], color=color, ls='--')
        axes[i, 0].set_ylabel(name)
    for ax, title in zip(axes[0], ('Loss · fit solid / validation dashed', 'Validation MAE · integer / continuous',
                                   'Validation RMSE · integer / continuous')):
        ax.set_title(title, fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Epoch')
    fig.tight_layout()
    save(fig, FIGURES / 'learning_curves.png')
    matrix = np.asarray(metrics['matrix'])
    fig, ax = plt.subplots(figsize=(7.1, 6))
    image = ax.imshow(matrix, cmap='Blues')
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, f'{matrix[i, j]:,}', ha='center', va='center', fontsize=7,
                color='white' if matrix[i, j] > matrix.max() * .55 else '#202432')
    ax.set(title='Official test · true versus suggested stars', xlabel='Suggested rating', ylabel='True rating',
           xticks=np.arange(10), yticks=np.arange(10), xticklabels=np.arange(1, 11), yticklabels=np.arange(1, 11))
    fig.colorbar(image, ax=ax, shrink=.8)
    save(fig, FIGURES / 'rating_confusion_matrix.png')


def product_diagram(classifier, tfidf):
    nodes = [('review', 'English review'), ('tokenizer', 'Shared tokenizer and vocabulary'),
             ('quality', 'Check token count and OOV rate'),
             ('features', 'Training-fitted TF-IDF' if tfidf else 'Pad or truncate to 512 token IDs'),
             ('mlp', 'Keras MLP'), ('decoder', 'Decode expected stars and within-one mass' if classifier
                                                  else 'Round regression score and attach validation interval'),
             ('result', 'Show suggested rating and allow override')]
    mmd = ['flowchart TD', *(f'  {key}["{label}"]' for key, label in nodes),
           *(f'  {a[0]} --> {b[0]}' for a, b in zip(nodes, nodes[1:])),
           '  quality -->|insufficient input| revise["Request a revised review"]']
    (FIGURES / 'product_flow.mmd').write_text('\n'.join(mmd) + '\n', encoding='utf-8')
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set(xlim=(0, 1), ylim=(0, len(nodes) + .15))
    ax.axis('off')
    for i, (_, label) in enumerate(nodes):
        y = len(nodes) - i - .4
        ax.add_patch(FancyBboxPatch((.12, y - .26), .52, .52, boxstyle='round,pad=.015',
                                    facecolor='#f4ede7', edgecolor='#a08071'))
        ax.text(.38, y, label, ha='center', va='center', fontsize=9)
        if i:
            ax.annotate('', (.38, y + .28), (.38, y + .72), arrowprops={'arrowstyle': '->', 'color': '#885946'})
    y = len(nodes) - 2.4
    ax.annotate('', (.72, y), (.65, y), arrowprops={'arrowstyle': '->', 'color': '#885946'})
    ax.text(.85, y, 'Request a revised review', ha='center', va='center', fontsize=8)
    save(fig, FIGURES / 'product_flow.png')


def main():
    configure_tensorflow(cpu_only=True)
    data_figures()
    selection = read_json(OUT / 'rating_selection.json')
    metrics = read_json(OUT / 'rating_test_metrics.json')
    for name in EXPERIMENTS:
        path = OUT / 'experiments' / f'{name}_42' / 'checkpoint.keras'
        architecture_figure(keras.models.load_model(path, compile=False), FIGURES / f'architecture_{name}')
    chosen = selection['selected']['name']
    deployment = OUT / 'deployment'
    deployment.mkdir(exist_ok=True)
    shutil.copyfile(FIGURES / f'architecture_{chosen}.png', deployment / 'architecture.png')
    compare_figures(selection, metrics)
    product_diagram(chosen in ('B', 'C', 'E'), chosen == 'A')


if __name__ == '__main__':
    main()
