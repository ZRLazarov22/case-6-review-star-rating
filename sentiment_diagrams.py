from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def describe(layer):
    title = {
        'token_ids': 'Float32 token IDs', 'word2vec': 'Embedding lookup',
        'spatial_dropout': 'Spatial dropout (0.20)', 'bilstm': 'Bidirectional LSTM (64 + 64, tanh and sigmoid gates)',
        'masked_average': 'Masked global average', 'zero_padding': 'Zero padded positions',
        'concatenate': 'Concatenate pooled features', 'dense_relu': 'Dense (ReLU)',
        'dropout': 'Dropout (0.40)', 'positive_score': 'Dense (sigmoid)',
    }.get(layer.name)
    if title is None:
        prefix, size = layer.name.rsplit('_', 1)
        title = f'Conv1D (128, kernel {size}, ReLU)' if prefix == 'conv' else f'Padding-aware max (kernel {size})'
    shape = ' × '.join(map(str, layer.output.shape[1:]))
    if layer.name == 'word2vec':
        title += ' (trainable)' if layer.trainable else ' (frozen)'
    return title, f'{shape}  ·  {layer.count_params():,} parameters'


def architecture_diagram(model, output, architecture, description):
    common = [['dense_relu'], ['dropout'], ['positive_score']]
    stages = [['token_ids'], ['word2vec']]
    if architecture == 'textcnn':
        stages += [['zero_padding'], ['conv_3', 'conv_5', 'conv_7'], ['max_3', 'max_5', 'max_7'], ['concatenate']]
    elif architecture == 'bilstm':
        stages += [['spatial_dropout'], ['bilstm']]
    else:
        stages += [['masked_average']]
    stages += common
    layers = {name: describe(model.get_layer(name)) for stage in stages for name in stage}
    assert sum(model.get_layer(name).count_params() for name in layers) == model.count_params()

    fig, axis = plt.subplots(figsize=(11, len(stages) * 0.9 + 1.0), facecolor='#f5f6ef')
    axis.set(xlim=(0, 1), ylim=(0, len(stages) + 1))
    axis.axis('off')
    fig.suptitle(description, x=0.5, y=0.98, fontsize=18, color='#243c32')
    mermaid = ['flowchart TD']
    previous = []
    for row, columns in enumerate(stages):
        y = len(stages) - row - 0.15
        centers = np.linspace(0.18, 0.82, 3) if len(columns) == 3 else [0.5]
        width = 0.29 if len(columns) == 3 else 0.79
        current = list(zip(columns, centers))
        for i, (name, x) in enumerate(current):
            title, detail = layers[name]
            rect = FancyBboxPatch((x - width / 2, y - 0.30), width, 0.60, boxstyle='round,pad=0.012,rounding_size=0.025',
                                  facecolor='#e5eee3', edgecolor='#a0baaa', linewidth=1)
            axis.add_patch(rect)
            axis.text(x, y + 0.09, title, ha='center', va='center', color='#203d30', fontsize=9 if len(columns) == 3 else 11)
            axis.text(x, y - 0.13, detail, ha='center', va='center', color='#4c6657', fontsize=9)
            mermaid.append(f'  {name}["{title}<br/>{detail}"]')
            sources = [previous[i]] if len(current) == len(previous) == 3 else previous
            for source, old_x in sources:
                axis.annotate('', (x, y + 0.31), (old_x, y + 0.69),
                              arrowprops={'arrowstyle': '->', 'color': '#668e75', 'lw': 1.1})
                mermaid.append(f'  {source} --> {name}')
        previous = current
    axis.text(0.5, 0.04, f'{model.count_params():,} total parameters  ·  Shapes exclude batch dimension',
              ha='center', va='bottom', color='#4c6657', fontsize=10)
    output = Path(output)
    fig.savefig(output.with_suffix('.png'), dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    output.with_suffix('.mmd').write_text('\n'.join(mermaid) + '\n', encoding='utf-8')


def product_diagram(path):
    steps = [
        (0.50, 0.92, 'English review text'),
        (0.50, 0.79, 'Normalize, tokenize, and look up token IDs'),
        (0.50, 0.66, 'Check known words and input length'),
        (0.50, 0.53, 'Truncate and right-pad to 512 float32 IDs'),
        (0.50, 0.40, 'Keras model computes a positive-class score'),
        (0.50, 0.27, 'Apply threshold and uncertainty band'),
        (0.50, 0.14, 'Show positive, negative, or uncertain sentiment'),
        (0.83, 0.53, 'Explain invalid input'),
    ]
    fig, axis = plt.subplots(figsize=(11, 6), facecolor='#f5f6ef')
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis('off')
    for i, (x, y, label) in enumerate(steps):
        width = 0.21 if i == 7 else 0.50
        box = FancyBboxPatch((x - width / 2, y - .044), width, .088,
                             boxstyle='round,pad=.007,rounding_size=.01', facecolor='#e5eee3', edgecolor='#a0baaa')
        axis.add_patch(box)
        axis.text(x, y, label, ha='center', va='center', fontsize=11, color='#203d30')
        if 0 < i < 7:
            axis.annotate('', (x, y + .05), (x, steps[i - 1][1] - .05),
                          arrowprops={'arrowstyle': '->', 'color': '#668e75'})
    axis.annotate('', (.82, .58), (.76, .66), arrowprops={'arrowstyle': '->', 'color': '#668e75'})
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
