"""Materialize the predeclared matrix; do not start experiments."""
import json
from pathlib import Path
from tomato_cv.io import save_json, file_sha256

ROOT = Path(__file__).resolve().parents[1]


if __name__ == '__main__':
    classes = json.loads((ROOT/'artifacts/manifests/class_to_index.json').read_text())
    common = {'task': 'classification', 'num_classes': len(classes), 'seed': 42, 'epochs': 30,
        'optimizer': 'AdamW', 'learning_rate': .001, 'weight_decay': .0001, 'schedule': 'cosine_to_1_percent',
        'architecture': 'shallow', 'augmentation': False, 'dropout': .2, 'pretrained': False,
        'class_mapping_sha256': file_sha256(ROOT/'artifacts/manifests/class_to_index.json')}
    specs = {'C01': {}, 'C02': {'augmentation': True}, 'C03': {'augmentation': True, 'architecture': 'deep'},
        'C04': {'augmentation': True, 'architecture': 'deep', 'weight_decay': .001},
        'C05': {'augmentation': True, 'architecture': 'deep', 'learning_rate': .0003},
        'C06': {'augmentation': True, 'architecture': 'residual'},
        'B01': {'architecture': 'resnet18', 'pretrained': True, 'augmentation': True},
        'B02': {'architecture': 'regnet_y_400mf', 'pretrained': True, 'augmentation': True}}
    for run_id, changes in specs.items():
        config = common | changes | {'run_id': run_id}
        if run_id.startswith('B'):
            config.update(normalization='imagenet', head_epochs=5, finetune_epochs=25, head_learning_rate=.001, backbone_learning_rate=.0001)
        else:
            config['normalization'] = 'train_only'
        save_json(ROOT/f'configs/experiments/{run_id}.json', config)
    for scale in [2, 3]:
        for variant in ['A', 'B']:
            name = f'S-{variant}{scale}'
            save_json(ROOT/f'configs/experiments/{name}.json', {'run_id': name, 'task': 'super_resolution',
                'scale': scale, 'residual': variant == 'B', 'd': 56, 's': 12, 'mapping_layers': 4,
                'seed': 42, 'optimizer': 'Adam', 'learning_rate': .001, 'weight_decay': 0,
                'batch_size': 32, 'patch_size': 32, 'max_steps': 100000, 'loss': 'MSE_Y_over_255',
                'lr_milestones': [50000, 75000], 'lr_gamma': .5, 'validation_every': 5000})
    print('Saved 12 configurations; no training launched.')
