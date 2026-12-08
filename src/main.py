#-------------------------------------------------------------------------------------------------------------------#
#--------Reference: Multimodal-Infomax (https://github.com/declare-lab/Multimodal-Infomax?tab=readme-ov-file)--------#
#-------------------------------------------------------------------------------------------------------------------#
import os
import gc
import torch
import argparse
import numpy as np
import random
import time
from pathlib import Path
from datetime import datetime
from uuid import uuid4
from run_record import record_config, write_json

from utils import *
from torch.utils.data import DataLoader
from solver import Solver
from config import get_args, get_config, output_dim_dict, criterion_dict
from data_loader import get_loader

# os.environ['CUDA_LAUNCH_BLOCKING'] = '7'

# torch.backends.cudnn.enabled = False
# os.environ["CUDA_VISIBLE_DEVICES"] = '6'
torch.cuda.set_device(0)
# torch.cuda.set_device(0)
# os.environ["CUDA_VISIBLE_DEVICES"] = '7'

def set_seed(seed, protocol='complete'):
    # torch.cuda.set_device(1)
    torch.set_default_tensor_type('torch.FloatTensor')
    torch.manual_seed(seed)
    if protocol == 'complete':
        random.seed(seed)
        np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        use_cuda = True


if __name__ == '__main__':
    args = get_args()
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    dataset = str.lower(args.dataset.strip())

    print(args.batch_size)
    set_seed(args.seed, args.seed_protocol)
    # Y = torch.rand(2, 3, device=try_gpu(1))'
    # print(Y)
    print("Start loading the data....")
    train_config = get_config(dataset, mode='train',
                              batch_size=args.batch_size)
    valid_config = get_config(dataset, mode='valid',
                              batch_size=args.batch_size)
    test_config = get_config(dataset, mode='test',  batch_size=args.batch_size)
    if args.data_path:
        for config in (train_config, valid_config, test_config):
            config.dataset_dir = config.data_dir = Path(args.data_path).resolve() / dataset.upper()

    # pretrained_emb saved in train_config here
    train_loader = get_loader(args, train_config, shuffle=True)
    # for i, x in enumerate(train_loader): 
    #     print(x)
    print(args.dataset, "!!!!!!!!!")

    print('Training data loaded!')
    valid_loader = get_loader(args, valid_config, shuffle=False)
    print('Validation data loaded!')
    test_loader = None if args.skip_test else get_loader(args, test_config, shuffle=False)
    print('Test split disabled.' if args.skip_test else 'Test data loaded!')
    print('Finish loading the data....')

    # torch.autograd.set_detect_anomaly(True)

    # addintional appending
    args.word2id = train_config.word2id

    # architecture parametersls
    #       768         20          5
    args.d_tin, args.d_vin, args.d_ain = train_config.tva_dim
    args.dataset = args.data = dataset
    args.when = args.when
    args.n_class = output_dim_dict.get(dataset, 1)
    args.criterion = criterion_dict.get(dataset, 'MSELoss')

    if args.run_dir is None:
        args.run_dir = str(Path(__file__).resolve().parents[1] / 'runs' /
                           ('{}_{}_{}'.format(dataset, datetime.now().strftime('%Y%m%d_%H%M%S'), uuid4().hex[:6])))
    args.run_dir = str(Path(args.run_dir).resolve())
    record_config(args)

    solver = Solver(args, train_loader=train_loader, dev_loader=valid_loader,
                    test_loader=test_loader, is_train=True)
    solver.train_and_eval()
    write_json(Path(args.run_dir) / 'result.json', {
        'status': 'passed', 'seed': args.seed, 'metrics': solver.best_dict,
        'metrics_split': 'validation' if args.skip_test else 'test',
        'smoke_only': bool(args.max_train_batches or args.max_eval_batches),
        'elapsed_seconds': time.time() - started,
        'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'protocol': args.selection_rule, 'stats': solver.run_stats, 'storage': solver.storage_stats})
