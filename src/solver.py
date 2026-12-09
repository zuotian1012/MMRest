import io
from contextlib import nullcontext
import PyMMLCNLoss
import torch
from torch import nn
import sys
import torch.optim as optim
import numpy as np
import time
import itertools
import shutil
import hashlib
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from datetime import datetime

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import accuracy_score, f1_score
from utils.eval_metrics import *
from utils.tools import *
from model import MMRest
from PyMMLCNLoss import PyMMLCNLoss
from optimizers import PSDAdam
from checkpoint import save_checkpoint, restore_checkpoint
from training_utils import average_accumulated_gradients
from run_record import write_json
from soft_prototypes import SoftPrototypeLoss, PrototypeOptimizer
from prototype_diagnostics import summarize_memberships
from model_storage import prune_unused_modules


class ConsoleFileTee(io.TextIOBase):
    def __init__(self, stream: io.TextIOBase, log_file):
        super().__init__()
        self.stream = stream
        self.log_file = log_file

    def writable(self):
        return True

    def write(self, data):
        if not data:
            return 0
        written = self.stream.write(data)
        self.log_file.write(data)
        return written

    def flush(self):
        self.stream.flush()
        self.log_file.flush()


class Solver(object):
    def __init__(self, hyp_params, train_loader, dev_loader, test_loader, is_train=True, model=None, pretrained_emb=None):
        # hyp_params==args
        self.hp = hp = hyp_params
        self.epoch_i = 0
        self.research_ema = None
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.test_loader = test_loader
        self.best_dict = None

        self.is_train = is_train
        
        self.model = model
        # Training hyperarams
        self.alpha = hp.alpha
        self.beta = hp.beta
        self.nce2 = hp.nce2
        self.nce3 = hp.nce3
        self.y_true = torch.tensor([])
        self.y_pre = torch.tensor([])
        self.p_value =[]
        self.t_statistic = []
        self.c_sim_loss = PyMMLCNLoss(v1=hp.v1, v2=hp.v2, xi=hp.xi, alpha_=hp.alpha_,
                                    max_clusters=hp.k, triplet_rule=hp.triplet_rule,
                                    reduction=hp.mmc_reduction, random_state=hp.cluster_seed)
        self.soft_prototypes = getattr(hp, 'cluster_mode', 'kmeans') == 'soft_prototypes'
        if self.soft_prototypes:
            self.c_sim_loss = SoftPrototypeLoss(
                v1=hp.v1, v2=hp.v2, xi=hp.xi, alpha_=hp.alpha_, max_clusters=hp.k,
                random_state=hp.cluster_seed, temperature=hp.prototype_temperature,
                semantic_weight=hp.prototype_semantic_weight, compact_weight=hp.prototype_compact_weight,
                route_norm=getattr(hp, 'prototype_route_norm', 'none'),
                assignment_mode=getattr(hp, 'prototype_assignment', 'soft'),
                gate_mode=getattr(hp, 'prototype_gate', 'none'),
                gate_penalty=getattr(hp, 'prototype_gate_penalty', .02),
                gate_threshold=getattr(hp, 'prototype_gate_threshold', .5),
                gate_initial_probability=getattr(hp, 'prototype_gate_initial_probability', .9))
        self.run_stats = dict(train_batches=0, valid_batches=0, test_batches=0,
                              main_steps=0, metric_steps=0, train_geometry=0, eval_geometry=0)
        self.update_batch = hp.update_batch

        # initialize the model
        if model is None:
            self.model = model = MMRest(hp, retain_unused_for_initialization=True)

        if torch.cuda.is_available():
            # if False:
            self.device = torch.device("cuda:0")
            # self.device = torch.device("cuda:7")
            model = model.to(self.device)

        else:
            self.device = torch.device("cpu")

        self.c_sim_loss.to(self.device)

        self.log_dir = Path(__file__).resolve().parent / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_path = Path(hp.run_dir) / 'training.log' if hp.run_dir else self.log_dir / f"{self.hp.dataset}_{timestamp}.log"
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        self._log_file = None
        self._stdout_logger = None
        self._stderr_logger = None

        # criterion
        if self.hp.dataset == "ur_funny":
            self.criterion = criterion = nn.CrossEntropyLoss(reduction="mean")
        else:  # mosi and mosei are regression datasets
            self.criterion = criterion = nn.L1Loss(reduction="mean")

        # optimizer
        self.optimizer = {}
        self.optimizer_metric = None

        if self.is_train:
            mmilb_param = []
            main_param = []
            bert_param = []
            
            for name, p in model.named_parameters():
                if p.requires_grad:
                    if 'bert' in name:
                        bert_param.append(p)
                    elif 'mi' in name:
                        mmilb_param.append(p)
                    else:
                        main_param.append(p)
                    
                for p in (mmilb_param+main_param):
                    if p.dim() > 1:  # only tensor with no less than 2 dimensions are possible to calculate fan_in/fan_out
                        # nn.init.xavier_normal_()
                        nn.init.xavier_normal_(p)

        if isinstance(model, MMRest) and not getattr(hp, 'keep_unused_modules', False):
            removed = prune_unused_modules(model)
            active = {id(parameter) for parameter in model.parameters()}
            bert_param = [parameter for parameter in bert_param if id(parameter) in active]
            main_param = [parameter for parameter in main_param if id(parameter) in active]
            mmilb_param = [parameter for parameter in mmilb_param if id(parameter) in active]
            print('Released {:,} forward-unused parameters after legacy initialization.'.format(removed))
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()

        optimizer_main_group = [
            {'params': bert_param, 'weight_decay': hp.weight_decay_bert, 'lr': hp.lr_bert},
            {'params': main_param, 'weight_decay': hp.weight_decay_main, 'lr': hp.lr_main}
        ]

        self.optimizer_main = getattr(torch.optim, self.hp.optim)(
            optimizer_main_group
        )
        self.storage_stats = {
            'unused_modules_pruned': getattr(model, 'unused_modules_pruned', False),
            'model_parameters': sum(parameter.numel() for parameter in model.parameters()),
            'model_parameter_bytes': sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()),
            'cuda_allocated_after_initialization_mib': (torch.cuda.memory_allocated() / 2**20
                                                       if self.device.type == 'cuda' else None),
        }

        if self.is_train:
            self._prepare_metric_optimizer()

        self.scheduler_main = ReduceLROnPlateau(
            self.optimizer_main, mode='min', patience=hp.when, factor=0.5, verbose=True)

    def _prepare_metric_optimizer(self):
        if self.optimizer_metric is not None:
            return

        feat_layer = getattr(self.model, 'clus_text', None)
        feat_dim = getattr(feat_layer, 'out_features', None) if feat_layer is not None else None
        if feat_dim is None:
            raise ValueError('Unable to determine feature dimension for PyMMLCNLoss parameters.')

        self.c_sim_loss._ensure_params(feat_dim, self.device)
        if self.soft_prototypes:
            self.optimizer_metric = PrototypeOptimizer(self.c_sim_loss, self.hp.lr_main, self.hp.weight_decay_main,
                                                       gate_lr=getattr(self.hp, 'prototype_gate_lr', .01))
            return

        metric_params = [p for p in self.c_sim_loss.parameters() if p.requires_grad]
        if not metric_params:
            return

        self.optimizer_metric = PSDAdam(
            metric_params,
            lr=self.hp.lr_main,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.hp.weight_decay_main
        )


    def _format_cluster_variance_log(self, prefix='', empty_message=''):
        if self.soft_prototypes and hasattr(self.c_sim_loss, 'last_diagnostics'):
            stats = self.c_sim_loss.last_diagnostics
            label = 'K_threshold' if getattr(self.hp, 'geometry_mode', 'hard') == 'soft_pairs' else 'K'
            return '{}{}={} usage={:.2f} entropy={:.3f}'.format(
                prefix, label, '{}/{}'.format(self.c_sim_loss._cached_K, self.hp.k),
                stats['effective_usage'], stats['assignment_entropy'])
        # The public snapshot calls this method but does not define it.
        # Report available cache size only; do not fabricate variance statistics.
        count = getattr(self.c_sim_loss, '_cached_K', 0)
        if count == 0:
            return empty_message
        return '{}K={} (variance statistics unavailable)'.format(prefix, count)

    @torch.no_grad()
    def _initialize_prototypes(self):
        # Use only the training loader, no geometry, and no batch-stat updates.
        was_training = self.model.training
        geometry = self.hp.use_geometry
        generator = getattr(self.train_loader, 'loader', self.train_loader).generator
        loader_rng = generator.get_state()
        features, labels = [], []
        try:
            self.model.eval()
            self.hp.use_geometry = False
            batches = self.hp.max_train_batches or len(self.train_loader)
            for batch in itertools.islice(self.train_loader, batches):
                text, visual, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
                _, ct, cv, ca = self.model(text.to(self.device), visual.to(self.device), audio.to(self.device),
                                         vlens, alens, tokens.to(self.device), types.to(self.device), mask.to(self.device))
                features.append(torch.cat([ct, cv, ca]).detach())
                labels.append(y.to(self.device).repeat(3, 1).reshape(-1))
            self.c_sim_loss.initialize(torch.cat(features), torch.cat(labels))
            if self.hp.run_dir:
                write_json(Path(self.hp.run_dir) / 'prototype-initialization.json', {
                    'feature_sha256': hashlib.sha256(torch.cat(features).cpu().numpy().tobytes()).hexdigest(),
                    'centers_sha256': hashlib.sha256(self.c_sim_loss.centers.detach().cpu().numpy().tobytes()).hexdigest(),
                    'train_modality_samples': sum(len(x) for x in features),
                    'sentiments': self.c_sim_loss.sentiments.cpu().tolist()})
            print('Initialized {} persistent prototypes from {} training features (L/V/A).'.format(
                self.hp.k, sum(len(x) for x in features)))
        finally:
            self.hp.use_geometry = geometry
            self.model.train(was_training)
            generator.set_state(loader_rng)

    @torch.no_grad()
    def _prototype_population(self):
        """Full training population at one fixed model state; restore loader RNG."""
        mode = self.model.training
        generator = getattr(self.train_loader, 'loader', self.train_loader).generator
        rng = generator.get_state()
        memberships, labels, modalities = [], [], []
        try:
            self.model.eval()
            for batch in self.train_loader:
                text, visual, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
                _, ct, cv, ca = self.model(text.to(self.device), visual.to(self.device), audio.to(self.device),
                                         vlens, alens, tokens.to(self.device), types.to(self.device), mask.to(self.device))
                q, _ = self.c_sim_loss.assignments(torch.cat([ct, cv, ca]))
                memberships.append(q.cpu().numpy())
                labels.append(np.tile(y.cpu().numpy().reshape(-1), 3))
                modalities.append(np.repeat(np.arange(3), len(y)))
            metric = self.c_sim_loss
            result = summarize_memberships(np.concatenate(memberships), np.concatenate(labels),
                                         np.concatenate(modalities), metric.routing_features(metric.centers).detach().cpu().numpy(),
                                         float(metric.routing_scale), metric.sentiments.cpu().numpy())
            if metric.gate_mode != 'none':
                result['gates'] = metric.gate_diagnostics()
                result['routing_policy'] = 'soft' if metric.training else 'thresholded'
            return result
        finally:
            self.model.train(mode)
            generator.set_state(rng)

    def _ensure_log_redirect(self):
        if self._log_file is not None:
            return
        self._log_file = open(self.log_path, 'a', encoding='utf-8')
        self._stdout_logger = ConsoleFileTee(self._original_stdout, self._log_file)
        self._stderr_logger = ConsoleFileTee(self._original_stderr, self._log_file)
        sys.stdout = self._stdout_logger
        sys.stderr = self._stderr_logger

    def _restore_console(self):
        if self._log_file is None:
            return
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr
        try:
            self._log_file.flush()
        finally:
            self._log_file.close()
        self._log_file = None
        self._stdout_logger = None
        self._stderr_logger = None


    ####################################################################
    #
    # Training and evaluation scripts
    #
    ####################################################################

    def train_and_eval(self):
        self._ensure_log_redirect()
        try:
            model = self.model

            optimizer_main = self.optimizer_main

            scheduler_main = self.scheduler_main

            # criterion for downstream task
            criterion = self.criterion

            # entropy estimate interval
            mem_size = 1

            def loader_states():
                return {name: getattr(loader, 'loader', loader).generator.get_state()
                        for name, loader in [('train', self.train_loader), ('valid', self.dev_loader), ('test', self.test_loader)] if loader is not None}

            print('Resolved configuration:', {k: v for k, v in vars(self.hp).items() if k != 'word2id'})
            print('Task reduction=mean; MMC reduction={}; eta={}; centers={}'.format(
                'constraint_weight' if self.soft_prototypes else self.hp.mmc_reduction, self.hp.eta,
                'persistent parameters' if self.soft_prototypes else 'previous training batch'))
            trace = []

            def train(model, optimizer, criterion, epochs, stage=1):
                epoch_loss = 0
                self.round3_aux_diagnostics = []
                model.train()
                self.c_sim_loss.train()
                num_batches = min(len(self.train_loader), self.hp.max_train_batches or len(self.train_loader))
                proc_loss, proc_size = 0, 0
                nce_loss = 0.0
                ba_loss = 0.0
                start_time = time.time()

                left_batch = self.update_batch
                optimizer_metric = self.optimizer_metric
                window_samples = 0
                seen_samples = 0

                for i_batch, batch_data in enumerate(itertools.islice(self.train_loader, num_batches)):
                    text, visual, vlens, audio, alens, y, l, bert_sent, bert_sent_type, bert_sent_mask, ids = batch_data
                    if i_batch % self.update_batch == 0:
                        optimizer.zero_grad()
                        if optimizer_metric is not None:
                            optimizer_metric.zero_grad()
                        window_samples = 0
                    dd = torch.device("cuda:0")
                    # dd = torch.device("cuda:7")
                    with torch.cuda.device(0):
                        # with torch.cuda.device(3):
                        text, visual, audio, y, l, bert_sent, bert_sent_type, bert_sent_mask = \
                            text.to(dd), visual.to(dd), audio.to(dd), y.to(dd), l.to(dd), bert_sent.to(dd), \
                            bert_sent_type.to(dd), bert_sent_mask.to(dd)

                        if self.hp.dataset == "ur_funny":
                            y = y.squeeze()

                    batch_size = y.size(0)

                    preds, clus_text, clus_visual, clus_acoustic = model(
                        text, visual, audio, vlens, alens,
                        bert_sent, bert_sent_type, bert_sent_mask, y=y, c_sim_loss=self.c_sim_loss)
                    self.run_stats['train_batches'] += 1
                    self.run_stats['train_geometry'] += int(model.geometry_executed)
                    feats_c = torch.cat([clus_text, clus_visual, clus_acoustic], dim=0)  # [3B, D]
                    labels_rep_c = y.repeat(3, 1).view(-1)  # [3B]
                    if i_batch == 0:
                        self.prototype_gradients = {}
                    if self.soft_prototypes and not bool(self.c_sim_loss.initialized):
                        loss_mmrest = feats_c.new_zeros(())
                    elif self.hp.use_mmc:
                        loss_mmrest = self.c_sim_loss(feats_c, labels_rep_c)
                        if self.soft_prototypes and i_batch == 0:
                            self.prototype_gradients = self.c_sim_loss.gradient_diagnostics(feats_c, labels_rep_c, self.hp.eta)
                    elif self.hp.use_geometry:
                        # Optional geometry-only variant: training labels update the cache,
                        # but the MMC objective is not differentiated or added.
                        with torch.no_grad():
                            self.c_sim_loss(feats_c, labels_rep_c)
                        loss_mmrest = feats_c.new_zeros(())
                    else:
                        loss_mmrest = feats_c.new_zeros(())
                    if stage == 1:
                        y_loss = criterion(preds, y)
                        if self.soft_prototypes and bool(self.c_sim_loss.initialized) and i_batch == 0:
                            self.first_train_batch_task_loss = float(y_loss.detach())
                            self.first_train_batch_geometry = getattr(model, 'last_geometry_diagnostics', None)
                            targets = (clus_text, clus_visual, clus_acoustic, self.c_sim_loss.centers,
                                       self.c_sim_loss.sentiment_logits, self.c_sim_loss.M_0, self.c_sim_loss.Delta_M)
                            names = ('features', 'centers', 'sentiment_logits', 'M_0', 'Delta_M')
                            if self.c_sim_loss.gate_mode != 'none':
                                targets += (self.c_sim_loss.gate_logits,)
                                names += ('gate_logits',)
                            grads = torch.autograd.grad(y_loss, targets, retain_graph=True, allow_unused=True)
                            norms = [0. if g is None else float(g.norm()) for g in grads]
                            self.prototype_gradients['task'] = dict(zip(
                                names,
                                [sum(v * v for v in norms[:3]) ** .5] + norms[3:]))

                        aux_mode = getattr(self.hp, 'round3_aux_gate', 'none')
                        if aux_mode != 'none' and bool(self.c_sim_loss.initialized):
                            from round3_auxiliary import agreement
                            aux_coefficient, diagnostics = agreement(y_loss, self.hp.eta * loss_mmrest,
                                model.round3_shared_representations, aux_mode)
                            self.round3_aux_diagnostics.append(diagnostics)
                            loss = y_loss + aux_coefficient * self.hp.eta * loss_mmrest
                        else:
                            loss = y_loss + self.hp.eta * loss_mmrest
                        if not torch.isfinite(loss):
                            raise RuntimeError('Nonfinite training loss')
                        (loss if self.update_batch == 1 else loss * batch_size).backward()
                        if getattr(self.hp, 'round3_fusion_ema', False) and i_batch == 0:
                            optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
                            audit = {name: {'in_optimizer': id(p) in optimized,
                                           'grad_norm': None if p.grad is None else float(p.grad.norm())}
                                     for name, p in model.named_parameters() if p.grad is not None}
                            assert audit and all(v['in_optimizer'] for v in audit.values())
                            assert any(v['grad_norm'] > 0 for v in audit.values())
                            write_json(Path(self.hp.run_dir) / 'fusion_ema_gradient_audit.json',
                                       {'epoch': epoch, 'parameters': audit, 'ema_active': self.research_ema is not None})

                    else:
                        raise ValueError('stage index can either be 0 or 1')

                    window_samples += batch_size
                    seen_samples += batch_size
                    if (i_batch + 1) % self.update_batch == 0 or i_batch + 1 == num_batches:
                        if self.update_batch > 1:
                            # Sample-weighted mean of microbatch objectives, including tail.
                            average_accumulated_gradients(itertools.chain(model.parameters(), self.c_sim_loss.parameters()), window_samples)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), self.hp.clip)
                        if optimizer_metric is not None:
                            torch.nn.utils.clip_grad_norm_(
                                list(self.c_sim_loss.parameters()), self.hp.clip)
                            optimizer_metric.step()
                            self.run_stats['metric_steps'] += int((self.hp.use_mmc or self.hp.use_geometry) and
                                (not self.soft_prototypes or bool(self.c_sim_loss.initialized)))
                            if self.soft_prototypes:
                                self.c_sim_loss.sync_cache()
                        optimizer.step()
                        self.run_stats['main_steps'] += 1
                        if self.research_ema is not None:
                            self.research_ema.update()

                    proc_loss += loss.item() * batch_size
                    proc_size += batch_size
                    epoch_loss += loss.item() * batch_size

                    if i_batch % self.hp.log_interval == 0 and i_batch > 0:
                        avg_loss = proc_loss / proc_size
                        elapsed_time = time.time() - start_time

                        avg_ba = ba_loss / proc_size
                        variance_msg = self._format_cluster_variance_log(prefix=" | ", empty_message='')
                        base_line = 'Epoch {:2d} | Batch {:3d}/{:3d} | Time/Batch(ms) {:5.2f} | Train Loss ({}) {:5.4f} | BA {:.4f}'. \
                            format(epochs, i_batch, num_batches, elapsed_time * 1000 / self.hp.log_interval,
                                'TASK+BA+CPC' if stage == 1 else 'Neg-lld', avg_loss, avg_ba)
                        print(base_line + variance_msg)
                        proc_loss, proc_size = 0, 0
                        ba_loss = 0.0
                        start_time = time.time()

                return epoch_loss / seen_samples

            def evaluate(model, criterion, epochs, test=False):
                if test and getattr(self.hp, 'skip_test', False):
                    raise RuntimeError('Test evaluation disabled for this diagnostic run')
                model.eval()
                self.c_sim_loss.eval()
                loader = self.test_loader if test else self.dev_loader
                total_loss = 0.0

                results = []
                truths = []
                seen_samples = 0
                cache_before = (getattr(self.c_sim_loss, '_cached_centers', None),
                                list(getattr(self.c_sim_loss, '_cached_centers_bins', [])))
                if cache_before[0] is not None:
                    cache_before = (cache_before[0].copy(), cache_before[1])

                with torch.no_grad():
                    for batch in itertools.islice(loader, self.hp.max_eval_batches or len(loader)):
                        text, vision, vlens, audio, alens, y, lengths, bert_sent, bert_sent_type, bert_sent_mask, ids = batch
                        dd = torch.device("cuda:0")
                        with torch.cuda.device(0):
                            text, audio, vision, y = text.to(
                                dd), audio.to(dd), vision.to(dd), y.to(dd)
                            lengths = lengths.to(dd)
                            bert_sent, bert_sent_type, bert_sent_mask = bert_sent.to(dd), bert_sent_type.to(dd), bert_sent_mask.to(dd)
                            if self.hp.dataset == 'iemocap':
                                y = y.long()

                            if self.hp.dataset == 'ur_funny':
                                y = y.squeeze()

                        batch_size = lengths.size(0)

                        preds, _, _, _ = model(
                            text, vision, audio, vlens, alens, bert_sent, bert_sent_type,
                            bert_sent_mask, c_sim_loss=self.c_sim_loss)
                        self.run_stats['test_batches' if test else 'valid_batches'] += 1
                        self.run_stats['eval_geometry'] += int(model.geometry_executed)
                        if self.hp.use_geometry and getattr(self.c_sim_loss, '_cached_K', 0) > 0 and not model.geometry_executed:
                            raise RuntimeError('Expected geometry branch was skipped')

                        if self.hp.dataset in ['mosi', 'mosei', 'mosei_senti'] and test:
                            criterion = nn.L1Loss()

                        total_loss += criterion(preds, y).item() * batch_size
                        seen_samples += batch_size

                        results.append(preds)
                        truths.append(y)

                if cache_before[0] is not None:
                    np.testing.assert_array_equal(cache_before[0], self.c_sim_loss._cached_centers)
                assert cache_before[1] == list(getattr(self.c_sim_loss, '_cached_centers_bins', []))
                avg_loss = total_loss / seen_samples

                results = torch.cat(results)
                truths = torch.cat(truths)
                return avg_loss, results, truths

            patience = self.hp.patience
            best_valid = float('inf')
            best_mae = float('inf')
            best_epoch = 0
            best_results = None
            best_truths = None
            validation_only = self.hp.selection_rule == 'validation'
            checkpoint_name = '{}_{}_full.pt'.format(
                self.hp.dataset, 'validation' if validation_only else 'geometry')
            if self.hp.triplet_rule == 'paper':
                checkpoint_name = checkpoint_name.replace('_full.pt', '_paper_full.pt')
            checkpoint_path = Path(__file__).resolve().parents[1] / 'pre_trained_models' / checkpoint_name
            if self.hp.run_dir:
                checkpoint_path = Path(self.hp.run_dir) / 'best.pt'
            print('Selection rule: {}'.format(self.hp.selection_rule))
            print('Triplet rule: {}'.format(self.hp.triplet_rule))
            start_epoch = 1
            if self.hp.resume:
                if not validation_only:
                    raise ValueError('Resume supports validation-only selection')
                requested_config = vars(self.hp).copy()
                resumed = restore_checkpoint(self.hp.resume, model, self.c_sim_loss, self.device,
                                             self.optimizer_main, self.optimizer_metric, self.scheduler_main, restore_rng=True)
                if not resumed.get('loader_states') or resumed['selection']['rule'] != 'validation':
                    raise ValueError('Resume requires a validation-best checkpoint with loader RNG states; last snapshots are inference-only in this trainer')
                allowed_changes = {'run_dir', 'resume', 'num_epochs', 'word2id', 'save_last_checkpoint',
                                   'keep_unused_modules', 'checkpoint_state', 'last_checkpoint_state'}
                changed = [k for k, v in resumed['config'].items() if k not in allowed_changes and requested_config.get(k) != v]
                anchor_key = 'prototype_gate_anchor_probability'
                if requested_config.get(anchor_key, 1.) != resumed['config'].get(anchor_key, 1.) and anchor_key not in changed:
                    changed.append(anchor_key)
                if changed:
                    raise ValueError('Resume configuration differs: {}'.format(changed))
                for name, loader in [('train', self.train_loader), ('valid', self.dev_loader), ('test', self.test_loader)]:
                    if loader is not None:
                        getattr(loader, 'loader', loader).generator.set_state(resumed['loader_states'][name])
                best_epoch = resumed['epoch']
                start_epoch = best_epoch + 1
                best_valid = resumed['selection']['best_valid']
                patience = resumed['selection']['patience']
                shutil.copy2(self.hp.resume, checkpoint_path)
                del resumed
            last_epoch = None
            for epoch in range(start_epoch, self.hp.num_epochs + 1):
                start = time.time()
                if self.soft_prototypes and epoch > self.hp.prototype_warmup_epochs and not bool(self.c_sim_loss.initialized):
                    self._initialize_prototypes()
                if (getattr(self.hp, 'research_ema_decay', 0.) and self.research_ema is None
                        and bool(self.c_sim_loss.initialized)):
                    from research_ema import ResearchEMA
                    self.research_ema = ResearchEMA((model, self.c_sim_loss), self.hp.research_ema_decay)
                if self.soft_prototypes and self.c_sim_loss.gate_mode != 'none':
                    strength = min(1., max(0., (epoch - self.hp.prototype_gate_start_epoch + 1)
                                           / self.hp.prototype_gate_ramp_epochs))
                    self.c_sim_loss.gate_strength.fill_(strength)
                    self.c_sim_loss.sync_cache()
                train_loss = train(model, optimizer_main, criterion, epoch, 1)
                variance_line = self._format_cluster_variance_log(prefix="    ", empty_message='    K=0 (no clusters cached)')
                if variance_line:
                    print(variance_line)
                with self.research_ema.average_parameters() if self.research_ema is not None else nullcontext():
                    val_loss, valid_predictions, valid_truths = evaluate(model, criterion, epoch, test=False)
                last_epoch = epoch
                if validation_only:
                    test_loss, results, truths = None, None, None
                else:
                    test_loss, results, truths = evaluate(model, criterion, epoch, test=True)

                end = time.time()
                duration = end - start
                scheduler_main.step(val_loss)
                trace_row = {'epoch': epoch, 'train_loss': train_loss, 'valid_mae': val_loss}
                if getattr(self.hp, 'round3_aux_gate', 'none') != 'none':
                    trace_row['auxiliary_agreement'] = self.round3_aux_diagnostics
                if self.research_ema is not None:
                    trace_row['ema'] = {'decay': self.research_ema.decay, 'updates': self.research_ema.steps,
                        'validation_weights': 'ema', 'train_population_weights': 'raw'}
                trace_row['learning_rates_next_epoch'] = [group['lr'] for group in optimizer_main.param_groups]
                if self.soft_prototypes:
                    trace_row['prototype_initialized'] = bool(self.c_sim_loss.initialized)
                    trace_row['prototype_last_train_batch'] = getattr(self.c_sim_loss, 'last_diagnostics', None)
                    trace_row['prototype_first_train_batch_gradient_norms_eta_scaled'] = getattr(self, 'prototype_gradients', None)
                    trace_row['first_train_batch_task_loss'] = getattr(self, 'first_train_batch_task_loss', None)
                    trace_row['first_train_batch_geometry'] = getattr(self, 'first_train_batch_geometry', None)
                    if bool(self.c_sim_loss.initialized) and getattr(self.hp, 'prototype_population_diagnostics', False):
                        trace_row['prototype_full_train'] = self._prototype_population()
                if self.hp.max_train_batches:
                    digest = hashlib.sha256()
                    for prefix, module in [('model', model), ('metric', self.c_sim_loss)]:
                        for name, parameter in module.named_parameters():
                            if parameter.grad is not None:
                                digest.update((prefix + name).encode())
                                digest.update(parameter.detach().cpu().numpy().tobytes())
                    trace_row['active_parameter_sha256'] = digest.hexdigest()
                trace.append(trace_row)
                if self.hp.run_dir:
                    write_json(Path(self.hp.run_dir) / 'epoch-trace.json', trace)

                print("-" * 50)
                epoch_line = 'Epoch {:2d} | Time {:5.4f} sec | Valid Loss {:5.4f}'.format(
                    epoch, duration, val_loss)
                if test_loss is not None:
                    epoch_line += ' | Test Loss {:5.4f}'.format(test_loss)
                print(epoch_line)
                print("-" * 50)

                if self.soft_prototypes and not bool(self.c_sim_loss.initialized):
                    print('Warmup epoch: validation logged; checkpoint selection starts after prototype initialization.')
                    continue
                if val_loss < best_valid:
                    patience = self.hp.patience
                    best_valid = val_loss
                    if validation_only:
                        best_epoch = epoch
                        with self.research_ema.average_parameters() if self.research_ema is not None else nullcontext():
                            save_checkpoint(
                                checkpoint_path, model, self.c_sim_loss, self.hp, epoch,
                                self.optimizer_main, self.optimizer_metric, self.scheduler_main,
                                {'best_valid': best_valid, 'patience': patience, 'rule': 'validation'},
                                None, None, loader_states=loader_states())
                        print('Saved validation-best checkpoint at {}'.format(checkpoint_path))
                    elif self.hp.dataset == "ur_funny":
                        eval_humor(results, truths, True)
                    elif test_loss < best_mae:
                        best_epoch = epoch
                        best_mae = test_loss
                        if self.hp.dataset in ["mosei_senti", "mosei"]:
                            eval_mosei_senti(results, truths, True)

                        elif self.hp.dataset == 'mosi':
                            eval_mosi(results, truths, True)
                        elif self.hp.dataset == 'iemocap':
                            eval_iemocap(results, truths)

                        best_results = results
                        best_truths = truths
                        save_checkpoint(
                            checkpoint_path, model, self.c_sim_loss, self.hp, epoch,
                            self.optimizer_main, self.optimizer_metric, self.scheduler_main,
                            {'best_valid': best_valid, 'best_mae': best_mae,
                             'patience': patience, 'rule': 'official_joint_validation_test'},
                            results, truths, loader_states=loader_states())
                        print('Saved full checkpoint at {}'.format(checkpoint_path))
                else:
                    patience -= 1
                    if patience == 0:
                        break

            # Legacy empty significance-test arrays are not experiment results.

            if validation_only:
                if best_epoch == 0:
                    raise RuntimeError('No finite validation-best checkpoint was saved')
                if getattr(self.hp, 'save_last_checkpoint', False):
                    if last_epoch is None:
                        raise ValueError('Saving a last checkpoint requires at least one training epoch')
                    last_path = Path(self.hp.run_dir) / 'last.pt'
                    # Keep final state BEFORE restoring best. A distinct rule
                    # prevents resume from silently treating last as best.
                    save_checkpoint(
                        last_path, model, self.c_sim_loss, self.hp, last_epoch,
                        self.optimizer_main, self.optimizer_metric, self.scheduler_main,
                        {'best_valid': best_valid, 'best_epoch': best_epoch, 'patience': patience,
                         'rule': 'validation_last', 'last_valid': val_loss},
                        None, None, loader_states=loader_states(),
                        state_policy=getattr(self.hp, 'last_checkpoint_state', 'full'))
                    torch.save({'epoch': last_epoch, 'predictions': valid_predictions.cpu(),
                                'truths': valid_truths.cpu()}, last_path.with_suffix('.validation-predictions.pt'))
                    write_json(Path(self.hp.run_dir) / 'last-checkpoint.json', {
                        'epoch': last_epoch, 'best_epoch': best_epoch, 'last_valid_mae': val_loss,
                        'best_valid_mae': best_valid, 'selection_rule': 'validation_last',
                        'resume_supported_by_trainer': False})
                    if 'prototype_full_train' in trace[-1]:
                        write_json(Path(self.hp.run_dir) / 'last-prototype-population.json', trace[-1]['prototype_full_train'])
                    print('Saved final-epoch state before restoring validation best: {}'.format(last_path))
                restored = restore_checkpoint(checkpoint_path, model, self.c_sim_loss, self.device)
                assert restored['epoch'] == best_epoch
                del restored
                if getattr(self.hp, 'skip_test', False):
                    mae, preds, truths = evaluate(model, criterion, best_epoch, test=False)
                    self.best_dict = {'mae': mae, 'best_epoch': best_epoch}
                    torch.save({'epoch': best_epoch, 'predictions': preds.cpu(), 'truths': truths.cpu()},
                               checkpoint_path.with_suffix('.validation-predictions.pt'))
                    if self.soft_prototypes and getattr(self.hp, 'prototype_population_diagnostics', False):
                        write_json(Path(self.hp.run_dir) / 'best-prototype-population.json', self._prototype_population())
                    print('Restored validation-best model; test split was not loaded or evaluated.')
                    return
                _, best_results, best_truths = evaluate(model, criterion, best_epoch, test=True)
                torch.save({'epoch': best_epoch, 'predictions': best_results.detach().cpu(),
                            'truths': best_truths.detach().cpu()},
                           checkpoint_path.with_suffix('.test-predictions.pt'))
                print('Test evaluated once after restoring the validation-best checkpoint.')
            print(f'Best epoch: {best_epoch}')
            if best_results is not None:
                if self.hp.dataset in ["mosei_senti", "mosei"]:
                    self.best_dict = eval_mosei_senti(best_results, best_truths, True)
                elif self.hp.dataset == 'mosi':
                    self.best_dict = eval_mosi(best_results, best_truths, True)
                elif self.hp.dataset == 'iemocap':
                    eval_iemocap(results, truths)
            sys.stdout.flush()
        finally:
            self._restore_console()
