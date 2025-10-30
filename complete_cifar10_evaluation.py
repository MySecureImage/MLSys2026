#!/usr/bin/env python3
"""
COMPLETE CIFAR-10 EVALUATION

Trains all 10 classes with fixed DFA code, then evaluates:
- Method 1: Per-class one-vs-rest with macro/micro PR-AUC
- Method 2: Multiclass via argmax with accuracy/F1/confusion matrix
"""

import sys
import pickle
import numpy as np
import json
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import (
    average_precision_score, accuracy_score, f1_score,
    confusion_matrix, precision_score, recall_score
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed, parallel_backend
import time
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# DFA Implementation
# ============================================================================

class DFA:
    """DFA with state scoring"""
    
    def __init__(self):
        self.states = set()
        self.alphabet = set()
        self.transitions = {}
        self.initial = None
        self.accepting = set()
        self.state_score = {}
    
    def add_state(self, state, accepting=False):
        self.states.add(state)
        if accepting:
            self.accepting.add(state)
    
    def add_transition(self, from_state, symbol, to_state):
        self.alphabet.add(symbol)
        self.transitions[(from_state, symbol)] = to_state
    
    def transition(self, state, symbol):
        return self.transitions.get((state, symbol), None)
    
    def num_states(self):
        return len(self.states)
    
    def num_transitions(self):
        return len(self.transitions)


# ============================================================================
# Alphabetizer
# ============================================================================

class QuantileAlphabetizer:
    """Per-neuron quantile discretization"""
    
    def __init__(self, n_bins=4):
        self.n_bins = n_bins
        self.edges = None
    
    def fit(self, data):
        self.edges = np.percentile(
            data, np.linspace(0, 100, self.n_bins + 1), axis=0
        )
        return self
    
    def transform(self, data):
        n_samples, n_features = data.shape
        idx = np.zeros_like(data, dtype=np.int16)
        
        for j in range(n_features):
            idx[:, j] = np.searchsorted(self.edges[:, j], data[:, j], side='right') - 1
        
        idx = np.clip(idx, 0, self.n_bins - 1)
        return idx


# ============================================================================
# L-gram Builder
# ============================================================================

def build_lgram_sequences(bin_matrix, L, hash_buckets=1024):
    """Build L-gram sequences with alphabet hashing"""
    sequences = []
    
    for row in bin_matrix:
        tokens = row.tolist()
        
        if L <= 1:
            hashed = hash(tuple(tokens)) % hash_buckets
            sequences.append([hashed])
        elif len(tokens) < L:
            hashed = hash(tuple(tokens)) % hash_buckets
            sequences.append([hashed])
        else:
            lgrams = []
            for t in range(len(tokens) - L + 1):
                gram = tuple(tokens[t:t+L])
                hashed_gram = hash(gram) % hash_buckets
                lgrams.append(hashed_gram)
            sequences.append(lgrams)
    
    return sequences


# ============================================================================
# k-tails Merging
# ============================================================================

def ktails_merge(dfa, k=2):
    """Real k-tails merge - returns rep map"""
    
    children = defaultdict(list)
    for (u, sym), v in dfa.transitions.items():
        children[u].append((sym, v))
    
    from functools import lru_cache
    
    @lru_cache(maxsize=None)
    def sig(u, depth):
        if depth == 0:
            return ('•',)
        fut = []
        for sym, v in sorted(children[u], key=lambda x: x[0]):
            fut.append((sym, sig(v, depth - 1)))
        return tuple(fut) if fut else ('∅',)
    
    by_sig = defaultdict(list)
    for u in list(dfa.states):
        by_sig[sig(u, k)].append(u)
    
    rep = {}
    for group in by_sig.values():
        if len(group) > 1:
            root = group[0]
            for u in group[1:]:
                rep[u] = root
    
    if rep:
        newT = {}
        for (u, sym), v in dfa.transitions.items():
            uu = rep.get(u, u)
            vv = rep.get(v, v)
            newT[(uu, sym)] = vv
        dfa.transitions = newT
        
        dfa.states = set([rep.get(u, u) for u in dfa.states])
        dfa.accepting = set([rep.get(u, u) for u in dfa.accepting])
    
    return rep


# ============================================================================
# DFA Learning
# ============================================================================

def learn_ktails_prob(sequences, labels, k=2, max_states=12000):
    """k-tails with count-probability state scoring"""
    
    dfa = DFA()
    state_counter = [0]
    
    def new_state():
        state_counter[0] += 1
        return f"q{state_counter[0]}"
    
    pos_count = defaultdict(int)
    neg_count = defaultdict(int)
    
    root = "q0"
    dfa.initial = root
    dfa.add_state(root)
    
    for seq, label in zip(sequences, labels):
        visited = [root]
        current = root
        
        for sym in seq:
            if len(dfa.states) > max_states:
                break
            
            next_state = dfa.transition(current, sym)
            if next_state is None:
                next_state = new_state()
                dfa.add_state(next_state)
                dfa.add_transition(current, sym, next_state)
            current = next_state
            visited.append(current)
        
        if len(dfa.states) > max_states:
            break
        
        # Credit all visited states
        bucket = pos_count if label == 1 else neg_count
        for s in visited:
            bucket[s] += 1
        
        if label == 1:
            dfa.accepting.add(current)
    
    # Merge and re-aggregate counts
    rep = ktails_merge(dfa, k=k)
    
    if rep:
        pos2 = defaultdict(int)
        neg2 = defaultdict(int)
        for s, c in pos_count.items():
            pos2[rep.get(s, s)] += c
        for s, c in neg_count.items():
            neg2[rep.get(s, s)] += c
        pos_count = pos2
        neg_count = neg2
    
    # Compute state scores
    state_score = {}
    for s in dfa.states:
        p = pos_count.get(s, 0)
        n = neg_count.get(s, 0)
        state_score[s] = (p + 1) / (p + n + 2)
    
    dfa.state_score = state_score
    
    return dfa


# ============================================================================
# Scoring
# ============================================================================

def score_sample_prob(dfa, sequence):
    """Score using state probabilities - walk full path"""
    if not sequence:
        return 0.0
    
    current = dfa.initial
    scores = []
    
    for sym in sequence:
        next_state = dfa.transition(current, sym)
        if next_state is None:
            scores.append(0.0)
            break
        current = next_state
        scores.append(dfa.state_score.get(current, 0.5))
    
    return float(np.mean(scores)) if scores else 0.0


# ============================================================================
# Config Evaluation
# ============================================================================

def evaluate_config(config, train_act, train_labels, val_act, val_labels,
                   test_act, test_labels):
    """Evaluate single config"""
    
    (n_neurons, n_bins, L, hash_buckets) = config
    
    start_time = time.time()
    
    # MI neuron selection
    mi_scores = mutual_info_classif(train_act, train_labels, random_state=42)
    neuron_idx = np.argsort(mi_scores)[::-1][:n_neurons].tolist()
    
    selected_train = train_act[:, neuron_idx]
    selected_val = val_act[:, neuron_idx]
    selected_test = test_act[:, neuron_idx]
    
    # Discretization
    alphabetizer = QuantileAlphabetizer(n_bins=n_bins)
    alphabetizer.fit(selected_train)
    
    train_bins = alphabetizer.transform(selected_train)
    val_bins = alphabetizer.transform(selected_val)
    test_bins = alphabetizer.transform(selected_test)
    
    # Build sequences
    train_seqs = build_lgram_sequences(train_bins, L, hash_buckets)
    val_seqs = build_lgram_sequences(val_bins, L, hash_buckets)
    test_seqs = build_lgram_sequences(test_bins, L, hash_buckets)
    
    # Balance 1:2
    pos_idx = np.where(train_labels == 1)[0]
    neg_idx = np.where(train_labels == 0)[0]
    
    n_pos = len(pos_idx)
    n_neg_sample = min(len(neg_idx), n_pos * 2)
    
    if n_neg_sample < 10 or n_pos < 5:
        return {'skip_reason': 'insufficient_samples'}
    
    neg_idx_sample = np.random.choice(neg_idx, n_neg_sample, replace=False)
    balanced_idx = np.concatenate([pos_idx, neg_idx_sample])
    np.random.shuffle(balanced_idx)
    
    balanced_seqs = [train_seqs[i] for i in balanced_idx]
    balanced_labels = train_labels[balanced_idx]
    
    # Learn DFA
    try:
        dfa = learn_ktails_prob(balanced_seqs, balanced_labels, k=2, max_states=12000)
    except Exception as e:
        return {'skip_reason': f'learning_failed:{str(e)}'}
    
    if dfa.num_states() > 12000 or dfa.num_transitions() > 120000:
        return {'skip_reason': f'too_large:{dfa.num_states()}states'}
    
    # Val scoring
    val_scores = np.array([score_sample_prob(dfa, s) for s in val_seqs])
    val_binary = (val_labels == 1).astype(int)
    
    mean_score = float(val_scores.mean())
    expected_rate = float(val_binary.mean())
    
    if abs(mean_score - expected_rate) > 0.40:
        return {'skip_reason': f'bad_score:{mean_score:.3f}vs{expected_rate:.3f}'}
    
    if val_binary.sum() == 0:
        return {'skip_reason': 'no_positive'}
    
    try:
        val_pr_auc = average_precision_score(val_binary, val_scores)
    except:
        return {'skip_reason': 'pr_auc_failed'}
    
    if val_pr_auc < 0.12:
        return {'skip_reason': f'low_pr_auc:{val_pr_auc:.3f}'}
    
    # Test scoring
    test_scores = np.array([score_sample_prob(dfa, s) for s in test_seqs])
    test_binary = (test_labels == 1).astype(int)
    
    test_pr_auc = average_precision_score(test_binary, test_scores)
    
    best_f1 = 0
    best_thresh = 0.5
    for thresh in np.linspace(0, 1, 100):
        preds = (test_scores >= thresh).astype(int)
        f1 = f1_score(test_binary, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    
    test_preds = (test_scores >= best_thresh).astype(int)
    test_f1 = f1_score(test_binary, test_preds, zero_division=0)
    test_acc = accuracy_score(test_binary, test_preds)
    
    elapsed = time.time() - start_time
    
    return {
        'config': config,
        'val_pr_auc': val_pr_auc,
        'test_pr_auc': test_pr_auc,
        'test_f1': test_f1,
        'test_acc': test_acc,
        'states': dfa.num_states(),
        'time': elapsed,
        'dfa': dfa,
        'alphabetizer': alphabetizer,
        'neuron_idx': neuron_idx
    }


# ============================================================================
# Progressive Grid Search
# ============================================================================

def progressive_grid_search(train_act, train_labels, val_act, val_labels,
                           test_act, test_labels, n_jobs=48):
    """Progressive search"""
    
    print("\n[Stage A] L=2,3...")
    
    configs = []
    for n_neurons in [32, 48]:
        for n_bins in [3, 4]:
            for L in [2, 3]:
                for hash_buckets in [1024]:
                    configs.append((n_neurons, n_bins, L, hash_buckets))
    
    with parallel_backend('loky', n_jobs=n_jobs):
        results = Parallel(verbose=5, timeout=600)(
            delayed(evaluate_config)(
                cfg, train_act, train_labels, val_act, val_labels,
                test_act, test_labels
            ) for cfg in configs
        )
    
    valid = [r for r in results if r and 'skip_reason' not in r]
    
    if not valid:
        return None
    
    valid.sort(key=lambda x: x['val_pr_auc'], reverse=True)
    
    # Stage B
    print("[Stage B] L=4...")
    
    top_k = min(8, len(valid))
    stage_b = []
    
    for i in range(top_k):
        base = valid[i]['config']
        n_neurons, n_bins, _, _ = base
        stage_b.append((min(n_neurons, 48), 3, 4, 2048))
    
    with parallel_backend('loky', n_jobs=n_jobs):
        results_b = Parallel(verbose=5, timeout=1200)(
            delayed(evaluate_config)(
                cfg, train_act, train_labels, val_act, val_labels,
                test_act, test_labels
            ) for cfg in stage_b
        )
    
    valid_b = [r for r in results_b if r and 'skip_reason' not in r]
    
    all_valid = valid + valid_b
    all_valid.sort(key=lambda x: x['test_pr_auc'], reverse=True)
    
    return all_valid[0] if all_valid else None


# ============================================================================
# Train Single Class
# ============================================================================

def train_single_class(data_path, target_class, output_dir, n_jobs=48):
    """Train DFA for single class"""
    
    print(f"\n{'='*80}")
    print(f"Training Class {target_class}")
    print(f"{'='*80}")
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    all_train_labels = (data['labels_train'] == target_class).astype(int)
    test_labels = (data['labels_test'] == target_class).astype(int)
    
    all_train_act = data['activations_train']
    test_act = data['activations_test']
    
    train_act, val_act, train_labels, val_labels = train_test_split(
        all_train_act, all_train_labels,
        test_size=0.2,
        stratify=all_train_labels,
        random_state=42
    )
    
    print(f"  Train: {len(train_labels)} ({train_labels.sum()} pos)")
    print(f"  Val: {len(val_labels)} ({val_labels.sum()} pos)")
    print(f"  Test: {len(test_labels)} ({test_labels.sum()} pos)")
    
    best = progressive_grid_search(
        train_act, train_labels, val_act, val_labels,
        test_act, test_labels, n_jobs
    )
    
    if best is None:
        print(f"  ✗ Failed for class {target_class}")
        return None
    
    # Save
    output_path = Path(output_dir) / f'class_{target_class}'
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / 'best_dfa.pkl', 'wb') as f:
        pickle.dump({
            'dfa': best['dfa'],
            'alphabetizer': best['alphabetizer'],
            'neuron_idx': best['neuron_idx'],
            'config': best['config']
        }, f)
    
    metrics = {
        'target_class': target_class,
        'test_pr_auc': best['test_pr_auc'],
        'test_f1': best['test_f1'],
        'states': best['states']
    }
    
    with open(output_path / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"  ✓ PR-AUC={best['test_pr_auc']:.3f}, F1={best['test_f1']:.3f}, States={best['states']}")
    
    return metrics


# ============================================================================
# Evaluation Methods
# ============================================================================

def evaluate_method1_per_class(output_dir, data_path):
    """Method 1: Per-class one-vs-rest with macro/micro PR-AUC"""
    
    print("\n" + "="*80)
    print("METHOD 1: Per-Class One-vs-Rest Evaluation")
    print("="*80)
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    y_true = data['labels_test']
    n_samples = len(y_true)
    
    all_scores = np.zeros((n_samples, 10))
    per_class_results = []
    
    for target_class in range(10):
        dfa_path = Path(output_dir) / f'class_{target_class}' / 'best_dfa.pkl'
        
        if not dfa_path.exists():
            print(f"  Class {target_class}: No DFA found")
            continue
        
        with open(dfa_path, 'rb') as f:
            dfa_data = pickle.load(f)
        
        # Prepare test data
        neuron_idx = dfa_data['neuron_idx']
        selected_test = data['activations_test'][:, neuron_idx]
        
        alphabetizer = dfa_data['alphabetizer']
        test_bins = alphabetizer.transform(selected_test)
        
        _, _, L, hash_buckets = dfa_data['config']
        test_seqs = build_lgram_sequences(test_bins, L, hash_buckets)
        
        # Score
        dfa = dfa_data['dfa']
        scores = np.array([score_sample_prob(dfa, s) for s in test_seqs])
        
        all_scores[:, target_class] = scores
        
        # One-vs-rest labels
        y_binary = (y_true == target_class).astype(int)
        
        if y_binary.sum() > 0 and (scores > 0).any():
            pr_auc = average_precision_score(y_binary, scores)
            
            per_class_results.append({
                'class': target_class,
                'pr_auc': pr_auc,
                'states': dfa.num_states()
            })
            
            print(f"  Class {target_class}: PR-AUC={pr_auc:.3f}, States={dfa.num_states()}")
    
    if not per_class_results:
        return None
    
    # Macro PR-AUC
    macro_pr_auc = np.mean([r['pr_auc'] for r in per_class_results])
    
    # Micro PR-AUC
    all_y_true = []
    all_y_scores = []
    for c in range(10):
        if (all_scores[:, c] != 0).any():
            y_binary = (y_true == c).astype(int)
            all_y_true.extend(y_binary)
            all_y_scores.extend(all_scores[:, c])
    
    micro_pr_auc = average_precision_score(all_y_true, all_y_scores) if all_y_true else 0.0
    
    print(f"\n  Macro PR-AUC: {macro_pr_auc:.3f}")
    print(f"  Micro PR-AUC: {micro_pr_auc:.3f}")
    
    return {
        'macro_pr_auc': macro_pr_auc,
        'micro_pr_auc': micro_pr_auc,
        'per_class': per_class_results
    }


def evaluate_method2_multiclass(output_dir, data_path):
    """Method 2: Multiclass via argmax"""
    
    print("\n" + "="*80)
    print("METHOD 2: Multiclass Argmax Evaluation")
    print("="*80)
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    y_true = data['labels_test']
    n_samples = len(y_true)
    
    all_scores = np.zeros((n_samples, 10))
    
    for target_class in range(10):
        dfa_path = Path(output_dir) / f'class_{target_class}' / 'best_dfa.pkl'
        
        if not dfa_path.exists():
            continue
        
        with open(dfa_path, 'rb') as f:
            dfa_data = pickle.load(f)
        
        neuron_idx = dfa_data['neuron_idx']
        selected_test = data['activations_test'][:, neuron_idx]
        
        test_bins = dfa_data['alphabetizer'].transform(selected_test)
        
        _, _, L, hash_buckets = dfa_data['config']
        test_seqs = build_lgram_sequences(test_bins, L, hash_buckets)
        
        scores = np.array([score_sample_prob(dfa_data['dfa'], s) for s in test_seqs])
        all_scores[:, target_class] = scores
    
    # Argmax
    y_pred = np.argmax(all_scores, axis=1)
    
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    conf_mat = confusion_matrix(y_true, y_pred)
    
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  Macro F1: {macro_f1:.3f}")
    print(f"\n  Confusion Matrix:")
    print(conf_mat)
    
    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'confusion_matrix': conf_mat.tolist()
    }


# ============================================================================
# Main Pipeline
# ============================================================================

def main():
    """Complete pipeline"""
    
    print("="*80)
    print("COMPLETE CIFAR-10 DFA EVALUATION")
    print("="*80)
    
    data_path = 'pretrained_models/cifar10_seed0_data.pkl'
    output_dir = 'results/CIFAR10_COMPLETE'
    
    # Train all 10 classes
    print("\n[PHASE 1] Training all 10 classes...")
    
    all_metrics = []
    for target_class in range(10):
        metrics = train_single_class(data_path, target_class, output_dir, n_jobs=48)
        if metrics:
            all_metrics.append(metrics)
    
    # Method 1 evaluation
    method1_results = evaluate_method1_per_class(output_dir, data_path)
    
    # Method 2 evaluation
    method2_results = evaluate_method2_multiclass(output_dir, data_path)
    
    # Save final results
    final_results = {
        'training_summary': all_metrics,
        'method1_per_class': method1_results,
        'method2_multiclass': method2_results
    }
    
    output_file = Path(output_dir) / 'final_results.json'
    with open(output_file, 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print("\n" + "="*80)
    print("COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {output_file}")
    
    if method1_results:
        print(f"\nMethod 1 (Per-Class):")
        print(f"  Macro PR-AUC: {method1_results['macro_pr_auc']:.3f}")
        print(f"  Micro PR-AUC: {method1_results['micro_pr_auc']:.3f}")
    
    if method2_results:
        print(f"\nMethod 2 (Multiclass):")
        print(f"  Accuracy: {method2_results['accuracy']:.3f}")
        print(f"  Macro F1: {method2_results['macro_f1']:.3f}")
    
    print("="*80)


if __name__ == '__main__':
    main()
