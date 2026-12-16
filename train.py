import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

fixed_environment = dict(PYTHONHASHSEED='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                         OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
if __name__ == '__main__' and any(os.environ.get(key) != value for key,value in fixed_environment.items()):
    environment = dict(os.environ, **fixed_environment)
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ames_data import load_data
from classification_metrics import evaluate, set_random_seed
from chem_kan_model import ChemKAN
from molecular_features import collate

ROOT = Path(__file__).resolve().parent
METRICS = ['ACC','F1','SE','SP','CCR','MCC','AUC','NPV','PPV']


def load_initial_state(config, config_path):
    path = Path(config['random_state_file'])
    if not path.is_absolute():
        path = Path(config_path).resolve().parent / path
    return torch.load(path, map_location='cpu', weights_only=False)


def prepare_randomness(state, seed_override, device):
    if seed_override is not None:
        set_random_seed(seed_override)
        generator = torch.Generator().manual_seed(seed_override)
        return generator
    if str(device).startswith('cuda'):
        torch.cuda.set_rng_state(state['torch_cuda_state'], device=torch.device(device))
    random.setstate(state['python_state'])
    np.random.set_state(state['numpy_state'])
    torch.set_rng_state(state['torch_cpu_state'])
    torch.backends.cudnn.deterministic = state['cudnn_deterministic']
    torch.backends.cudnn.benchmark = state['cudnn_benchmark']
    generator = torch.Generator()
    generator.set_state(state['loader_generator_state'])
    return generator


def configure_runtime(config):
    settings = config.get('reproducibility', {})
    torch.set_num_threads(settings.get('num_threads', 1))
    interop = settings.get('num_interop_threads', 1)
    if torch.get_num_interop_threads() != interop:
        torch.set_num_interop_threads(interop)
    torch.use_deterministic_algorithms(settings.get('deterministic_algorithms', True))
    torch.backends.cuda.matmul.allow_tf32 = settings.get('allow_tf32', False)
    torch.backends.cudnn.allow_tf32 = settings.get('allow_tf32', False)
    torch.set_float32_matmul_precision('highest')


def make_optimizer(model, config):
    kwargs = dict(lr=config['lr'], weight_decay=config['weight_decay'])
    name = config.get('optimizer', 'Adam')
    if name == 'SGD':
        return torch.optim.SGD(model.parameters(), momentum=config.get('momentum', 0),
                               nesterov=config.get('nesterov', False), **kwargs)
    optimizer = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW}[name]
    return optimizer(model.parameters(), betas=(config.get('beta1', .9),
                                                config.get('beta2', .999)), **kwargs)


@torch.inference_mode()
def predict(model, batches, device):
    model.eval()
    logits, labels, smiles = [], [], []
    for batch in batches:
        batch = batch.to(device)
        out, _ = model(batch)
        logits.append(out.detach().cpu().reshape(-1))
        labels.append(batch.labels.detach().cpu().reshape(-1))
        smiles.extend(batch.smiles_str)
    output, truth = torch.cat(logits), torch.cat(labels)
    values = dict(zip(METRICS,map(float,evaluate(truth,output))))
    return values, pd.DataFrame(dict(smiles=smiles,label=truth.numpy().astype(int),
                                     probability=torch.sigmoid(output).numpy()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'configs/experiment.json')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    return args


def main():
    args = parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    configure_runtime(config)
    patience = config.get('patience',20)
    selection = config.get('selection','validation_auc')
    initial_state = load_initial_state(config,args.config)
    graphs,stats = load_data(args.data_dir,
        split_seed=config['split_seed'],split_file=config['split_file'])
    train_generator = prepare_randomness(initial_state,args.seed,args.device)
    positives = stats['train']['positive']
    pos_weight = (stats['train']['negative']/positives*config.get('pos_weight_factor',1.0)
                  if config.get('class_balance',True) else None)
    kwargs = dict(config['model_kwargs'],pos_weight=pos_weight)
    model = ChemKAN(**kwargs).to(args.device)
    output = args.output or ROOT/'runs'/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True,exist_ok=False)
    def make_loader(split, shuffle=False):
        return DataLoader(graphs[split],batch_size=config['batch_size'] if shuffle else config.get('evaluation_batch_size',128),shuffle=shuffle,
            collate_fn=collate,num_workers=0,pin_memory=args.device.startswith('cuda'),
            generator=train_generator if shuffle else None)
    train_loader, validation_loader = make_loader('train',True),make_loader('validation')
    optimizer = make_optimizer(model,config)
    used_config = dict(config, selection=selection, pos_weight=pos_weight, model_kwargs=kwargs)
    if args.seed is not None:
        used_config['seed'] = args.seed
    (output/'config.json').write_text(json.dumps(used_config,indent=2),encoding='utf-8')
    best_auc,best_epoch,misses = -np.inf,0,0
    best_state = None
    stop_reason = 'max_epochs'
    history = []
    for epoch in range(1,config['max_epochs']+1):
        model.train()
        loss_sum,seen = 0.,0
        for batch in train_loader:
            batch = batch.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits,_ = model(batch)
            loss = model.loss_cal(logits,batch.labels.unsqueeze(1))
            loss.backward()
            if config.get('grad_clip',0):
                torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'])
            optimizer.step()
            loss_sum += float(loss.detach())*int(batch.num_graphs)
            seen += int(batch.num_graphs)
        validation_metrics,_ = predict(model,validation_loader,args.device)
        if validation_metrics['AUC'] > best_auc:
            best_auc,best_epoch,misses = validation_metrics['AUC'],epoch,0
            if selection == 'validation_auc':
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            misses += 1
        record = dict(epoch=epoch,train_loss=loss_sum/seen,validation_AUC=validation_metrics['AUC'],
                      best_validation_AUC=best_auc,best_epoch=best_epoch)
        history.append(record)
        pd.DataFrame(history).to_csv(output/'history.csv',index=False)
        print(json.dumps(record),flush=True)
        if config.get('early_stopping',False) and misses >= patience:
            stop_reason = 'validation_auc_patience'
            break
    selected_epoch = best_epoch if selection == 'validation_auc' else epoch
    if selection == 'validation_auc':
        model.load_state_dict(best_state)
    selected_validation_auc = best_auc if selection == 'validation_auc' else validation_metrics['AUC']
    final_checkpoint = dict(
        model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        config=used_config,epoch=selected_epoch,epochs_trained=epoch,
        selected_epoch=selected_epoch,selection=selection,
        validation_AUC=selected_validation_auc,best_validation_AUC=best_auc,
        best_validation_epoch=best_epoch,stop_reason=stop_reason)
    torch.save(final_checkpoint,output/'final.pt')
    rows = []
    for split in ['train','validation','test']:
        metrics, predictions = predict(model,make_loader(split),args.device)
        predictions.to_csv(output/f'{split}_predictions.csv',index=False)
        row = dict(split=split,selection=selection,selected_epoch=selected_epoch,epochs_trained=epoch,
                   best_validation_epoch=best_epoch,stop_reason=stop_reason,**metrics)
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
    test_metrics = next(row for row in rows if row['split']=='test')
    print(json.dumps(dict(output=str(output),best_validation_AUC=best_auc,
                         best_validation_epoch=best_epoch,selected_epoch=selected_epoch,epochs_trained=epoch,
                         selection=selection,stop_reason=stop_reason,test_metrics=test_metrics)))


if __name__=='__main__':
    main()
