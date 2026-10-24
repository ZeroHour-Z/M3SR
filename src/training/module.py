

import json
import random
from pathlib import Path

import torch
import pytorch_lightning as pl
from ..models import CGCDotProductPredictionHead, DotProductPredictionHead, BehaviorClassificationHead
from ..evaluation.metrics import recalls_and_ndcgs_for_ks


class RecModel(pl.LightningModule):
    def __init__(self,
            backbone: torch.nn.Module,
            b_head: bool = False,
            predict_behavior: bool = False,
            behavior_loss_weight: float = 0.1,
            save_user_metrics: bool = False,
        ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        self.n_b = backbone.n_b
        if b_head:
            self.head = CGCDotProductPredictionHead(backbone.d_model, self.n_b, 3, 1, backbone.num_items, self.backbone.embedding.token)
        else:
            self.head = DotProductPredictionHead(backbone.d_model, backbone.num_items, self.backbone.embedding.token)
        self.loss = torch.nn.CrossEntropyLoss(ignore_index=0)

        self.predict_behavior = predict_behavior
        self.behavior_loss_weight = behavior_loss_weight
        self.save_user_metrics = save_user_metrics
        if predict_behavior:
            self.behavior_head = BehaviorClassificationHead(backbone.d_model, self.n_b)
            self.behavior_loss = torch.nn.CrossEntropyLoss(ignore_index=0)

    def forward(self, input_ids, b_seq):
        return self.backbone(input_ids, b_seq)


    def training_step(self, batch, batch_idx):
        input_ids = batch['input_ids']
        b_seq = batch['behaviors']
        outputs = self(input_ids, b_seq)
        outputs = outputs.view(-1, outputs.size(-1))
        labels = batch['labels']
        labels = labels.view(-1)

        valid = labels > 0
        valid_index = valid.nonzero(as_tuple=True)[0]
        auxiliary_loss = getattr(self.backbone, 'auxiliary_loss', None)
        if valid_index.numel() == 0:
            total_loss = outputs.sum() * 0.0
            if auxiliary_loss is not None:
                total_loss = total_loss + auxiliary_loss
            return {'loss': total_loss.unsqueeze(0)}

        valid_outputs = outputs[valid_index]
        valid_b_seq = b_seq.view(-1)[valid_index]
        valid_labels = labels[valid_index]
        valid_logits = self.head(valid_outputs, valid_b_seq)

        item_loss = self.loss(valid_logits, valid_labels)
        total_loss = item_loss
        if auxiliary_loss is not None:
            total_loss = total_loss + auxiliary_loss

        if self.predict_behavior:
            behavior_labels = batch['behavior_labels'].view(-1)
            valid_behavior_labels = behavior_labels[valid_index]
            behavior_logits = self.behavior_head(valid_outputs)
            b_loss = self.behavior_loss(behavior_logits, valid_behavior_labels)
            total_loss = total_loss + self.behavior_loss_weight * b_loss

        total_loss = total_loss.unsqueeze(0)
        return {'loss': total_loss}

    def training_epoch_end(self, training_step_outputs):
        loss = torch.cat([o['loss'] for o in training_step_outputs], 0).mean()
        self.log('train_loss', loss)

    def validation_step(self, batch, batch_idx):
        input_ids = batch['input_ids']
        b_seq = batch['behaviors']
        outputs = self(input_ids, b_seq)


        last_outputs = outputs[:, -1, :]
        last_b_seq = b_seq[:,-1]

        if self.predict_behavior:
            pred_b_seq = self.behavior_head(last_outputs).argmax(dim=-1)
        else:
            pred_b_seq = None


        b_for_item = pred_b_seq if pred_b_seq is not None else last_b_seq
        if 'full_ranking' in batch:
            return self._full_ranking_validation(batch, last_outputs, b_for_item, last_b_seq)

        candidates = batch['candidates']
        if candidates.dim() == 1:
            candidates = candidates.unsqueeze(0)
        else:
            candidates = candidates.view(candidates.size(0), -1)
        if 'mbht_customized_eval' in batch:
            candidates = self._replace_seen_mbht_candidates(candidates, input_ids)
        logits = self.head(last_outputs, b_for_item, candidates)
        labels = batch['labels']
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        else:
            labels = labels.view(labels.size(0), -1)
        eval_ks = [k for k in [1, 5, 10, 20, 50] if k <= logits.size(1)]
        batch_size = int(labels.size(0))
        metrics = recalls_and_ndcgs_for_ks(logits, labels, eval_ks)
        metric_weights = {name: batch_size for name in metrics}

        if self.save_user_metrics:
            metrics['__user_metrics__'] = self._build_user_metrics(batch, logits, labels, eval_ks)




        if 'purchase_group' in batch:
            group_ids = batch['purchase_group'].view(-1)
            group_names = {0: 'low_purchase', 1: 'medium_purchase', 2: 'high_purchase'}
            for group_code, group_name in group_names.items():
                group_mask = (group_ids == group_code)
                if group_mask.any():
                    group_count = int(group_mask.sum().item())
                    g_metrics = recalls_and_ndcgs_for_ks(logits[group_mask], labels[group_mask], eval_ks)
                    for metric_name, metric_value in g_metrics.items():
                        key = f'Group:{group_name}:{metric_name}'
                        metrics[key] = metric_value
                        metric_weights[key] = group_count


        last_b_seq = last_b_seq.view(-1)
        valid_behavior_codes = torch.unique(last_b_seq[last_b_seq > 0])
        for behavior_code in valid_behavior_codes.tolist():
            behavior_mask = (last_b_seq == behavior_code)
            if behavior_mask.any():
                behavior_count = int(behavior_mask.sum().item())
                b_metrics = recalls_and_ndcgs_for_ks(logits[behavior_mask], labels[behavior_mask], eval_ks)
                for metric_name, metric_value in b_metrics.items():
                    key = f'B{behavior_code}:{metric_name}'
                    metrics[key] = metric_value
                    metric_weights[key] = behavior_count


        if self.predict_behavior:
            b_true = last_b_seq.view(-1)
            valid_mask = b_true > 0
            if valid_mask.any():
                valid_count = int(valid_mask.sum().item())
                b_acc = (pred_b_seq.view(-1)[valid_mask] == b_true[valid_mask]).float().mean().item()
                metrics['Behavior_Acc'] = b_acc
                metric_weights['Behavior_Acc'] = valid_count

                for bc in torch.unique(b_true[valid_mask]).tolist():
                    bc_mask = (b_true == bc)
                    if bc_mask.any():
                        bc_count = int(bc_mask.sum().item())
                        bc_acc = (pred_b_seq.view(-1)[bc_mask] == b_true[bc_mask]).float().mean().item()
                        key = f'B{int(bc)}_Behavior_Acc'
                        metrics[key] = bc_acc
                        metric_weights[key] = bc_count

        metrics['__weights__'] = metric_weights
        return metrics

    def _replace_seen_mbht_candidates(self, candidates, input_ids):
        candidate_rows = candidates.detach().cpu().tolist()
        history_rows = input_ids.detach().cpu().tolist()
        for row_index, seen_items in enumerate(history_rows):
            seen = set(seen_items)
            for candidate_index in range(1, len(candidate_rows[row_index])):
                candidate = candidate_rows[row_index][candidate_index]
                if candidate in seen:
                    replacement = random.randint(1, self.backbone.num_items)
                    while replacement in seen:
                        replacement = random.randint(1, self.backbone.num_items)
                    candidate_rows[row_index][candidate_index] = replacement
        return torch.tensor(
            candidate_rows,
            dtype=candidates.dtype,
            device=candidates.device,
        )

    def _full_ranking_validation(self, batch, last_outputs, b_for_item, last_b_seq):
        logits = self.head(last_outputs, b_for_item)
        answers = batch['answer_ids'].view(-1)
        history_ids = batch['history_ids']
        batch_rows = torch.arange(logits.size(0), device=logits.device)
        answer_scores = logits[batch_rows, answers].clone()

        logits[:, 0] = -torch.inf
        history_rows = batch_rows.unsqueeze(1).expand_as(history_ids)
        valid_history = history_ids > 0
        logits[history_rows[valid_history], history_ids[valid_history]] = -torch.inf

        logits[batch_rows, answers] = answer_scores

        eval_ks = [1, 5, 10, 20, 50]
        top_items = logits.topk(max(eval_ks), dim=1).indices
        matches = top_items.eq(answers.unsqueeze(1))
        metrics = self._single_answer_metrics(matches, eval_ks)
        batch_size = int(answers.size(0))
        metric_weights = {name: batch_size for name in metrics}

        if 'purchase_group' in batch:
            group_ids = batch['purchase_group'].view(-1)
            group_names = {0: 'low_purchase', 1: 'medium_purchase', 2: 'high_purchase'}
            for group_code, group_name in group_names.items():
                group_mask = group_ids == group_code
                if group_mask.any():
                    group_count = int(group_mask.sum().item())
                    group_metrics = self._single_answer_metrics(matches[group_mask], eval_ks)
                    for metric_name, metric_value in group_metrics.items():
                        key = f'Group:{group_name}:{metric_name}'
                        metrics[key] = metric_value
                        metric_weights[key] = group_count

        last_b_seq = last_b_seq.view(-1)
        for behavior_code in torch.unique(last_b_seq[last_b_seq > 0]).tolist():
            behavior_mask = last_b_seq == behavior_code
            behavior_count = int(behavior_mask.sum().item())
            behavior_metrics = self._single_answer_metrics(matches[behavior_mask], eval_ks)
            for metric_name, metric_value in behavior_metrics.items():
                key = f'B{behavior_code}:{metric_name}'
                metrics[key] = metric_value
                metric_weights[key] = behavior_count

        metrics['__weights__'] = metric_weights
        return metrics

    @staticmethod
    def _single_answer_metrics(matches, ks):
        metrics = {}
        ranks = torch.arange(matches.size(1), device=matches.device).unsqueeze(0)
        for k in ks:
            hits = matches[:, :k]
            recall = hits.any(dim=1).float()
            discounts = torch.where(
                hits,
                1.0 / torch.log2(ranks[:, :k].float() + 2.0),
                torch.zeros_like(ranks[:, :k], dtype=torch.float),
            ).sum(dim=1)
            metrics[f'Recall@{k}'] = recall.mean().item()
            metrics[f'NDCG@{k}'] = discounts.mean().item()
        return metrics


    def _build_user_metrics(self, batch, logits, labels, eval_ks):
        ranks = (-logits.detach().cpu()).argsort(dim=1)
        labels_cpu = labels.detach().cpu().float()
        user_ids = batch.get('user_id')
        purchase_counts = batch.get('purchase_count')
        purchase_groups = batch.get('purchase_group')
        if user_ids is None:
            user_ids = torch.arange(labels_cpu.size(0)).view(-1, 1)
        rows = []
        for row_idx in range(labels_cpu.size(0)):
            positives = set(labels_cpu[row_idx].nonzero(as_tuple=True)[0].tolist())
            ranked = ranks[row_idx].tolist()
            positive_ranks = [ranked.index(pos) + 1 for pos in positives if pos in ranked]
            best_rank = min(positive_ranks) if positive_ranks else None
            denom = float(labels_cpu[row_idx].sum().item())
            record = {
                'user_id': int(user_ids.view(-1)[row_idx].detach().cpu().item()),
                'purchase_count': int(purchase_counts.view(-1)[row_idx].detach().cpu().item()) if purchase_counts is not None else None,
                'purchase_group': int(purchase_groups.view(-1)[row_idx].detach().cpu().item()) if purchase_groups is not None else None,
                'best_rank': best_rank,
            }
            for k in eval_ks:
                topk = ranked[:k]
                hits = sum(1 for pos in positives if pos in topk)
                record[f'HR@{k}'] = 1.0 if hits > 0 else 0.0
                record[f'Recall@{k}'] = hits / denom if denom > 0 else 0.0
                dcg = 0.0
                for rank_pos, candidate_idx in enumerate(topk, start=1):
                    if candidate_idx in positives:
                        dcg += 1.0 / torch.log2(torch.tensor(rank_pos + 1.0)).item()
                ideal_hits = min(int(denom), k)
                idcg = sum(1.0 / torch.log2(torch.tensor(pos + 2.0)).item() for pos in range(ideal_hits))
                record[f'NDCG@{k}'] = dcg / idcg if idcg > 0 else 0.0
            rows.append(record)
        return rows

    def _json_safe_hparams(self):
        out = {}
        for key, value in dict(self.hparams).items():
            try:
                json.dumps(value)
                out[key] = value
            except TypeError:
                out[key] = str(value)
        out['backbone'] = {
            'class': self.backbone.__class__.__name__,
            'd_model': getattr(self.backbone, 'd_model', None),
            'num_items': getattr(self.backbone, 'num_items', None),
            'n_b': getattr(self.backbone, 'n_b', None),
            'behavior_guided_ca': getattr(self.backbone, 'behavior_guided_ca', None),
            'guidance_behavior_code': getattr(self.backbone, 'guidance_behavior_code', None),
            'use_mamba_interest': getattr(self.backbone, 'use_mamba_interest', None),
        }
        return out

    def _write_results(
        self,
        metrics,
        user_metric_rows=None,
        metrics_filename='metrics.json',
        group_metrics_filename='user_group_metrics.json',
        user_metrics_prefix='user_metrics_epoch',
    ):
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and getattr(trainer, 'fast_dev_run', False):
            return
        if trainer is not None and hasattr(trainer, 'is_global_zero') and not trainer.is_global_zero:
            return
        root = getattr(trainer, 'default_root_dir', 'default') if trainer is not None else 'default'
        exp_name = str(root).strip('/').replace('/', '__') or 'default'
        result_dir = Path('results') / exp_name
        result_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            'epoch': int(getattr(self, 'current_epoch', 0)),
            'metrics': metrics,
        }
        with (result_dir / metrics_filename).open('w') as f:
            json.dump(payload, f, indent=2)

        group_metrics = {k: v for k, v in metrics.items() if k.startswith('Group:')}
        with (result_dir / group_metrics_filename).open('w') as f:
            json.dump(group_metrics, f, indent=2)

        if user_metric_rows:
            user_metrics_path = result_dir / f'{user_metrics_prefix}{int(getattr(self, "current_epoch", 0))}.jsonl'
            with user_metrics_path.open('w') as f:
                for row in user_metric_rows:
                    f.write(json.dumps(row) + '\n')

        config_path = result_dir / 'config.json'
        if not config_path.exists():
            with config_path.open('w') as f:
                json.dump(self._json_safe_hparams(), f, indent=2)

    def _eval_epoch_end(self, step_outputs, prefix, **write_kwargs):
        all_keys = set()
        user_metric_rows = []
        for output in step_outputs:
            all_keys.update(output.keys())
            if '__user_metrics__' in output:
                user_metric_rows.extend(output['__user_metrics__'])

        aggregated = {}
        all_keys.discard('__weights__')
        all_keys.discard('__user_metrics__')
        for k in sorted(all_keys):
            weighted_sum = 0.0
            total_weight = 0.0
            for o in step_outputs:
                if k in o:
                    weight = float(o.get('__weights__', {}).get(k, 1.0))
                    weighted_sum += float(o[k]) * weight
                    total_weight += weight
            if total_weight > 0:
                value = weighted_sum / total_weight
                aggregated[k] = value
                self.log(f'{prefix}:{k}', value)
        self._write_results(aggregated, user_metric_rows, **write_kwargs)

    def validation_epoch_end(self, validation_step_outputs):
        self._eval_epoch_end(validation_step_outputs, 'Val')

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def test_epoch_end(self, test_step_outputs):
        self._eval_epoch_end(
            test_step_outputs,
            'Test',
            metrics_filename='test_metrics.json',
            group_metrics_filename='test_user_group_metrics.json',
            user_metrics_prefix='test_user_metrics_epoch',
        )
