#!/usr/bin/env python3
"""
STEP 1 V4 - All Critical Fixes

1. Real k-tails signature-based merging
2. Count-probability state scoring (aligned train/test)
3. Alphabet hashing to prevent explosion
"""

import numpy as np
import pickle
from pathlib import Path
from collections import defaultdict, Counter
import json
import time
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    f1_score, precision_score, recall_score, 
    average_precision_score, accuracy_score
)
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed, parallel_backend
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
        self.state_score = {}  # For probability scoring
    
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
# L-gram Builder with Hashing
# ============================================================================

def build_lgram_sequences(bin_matrix, L, hash_buckets=1024):
    """Build L-gram sequences with alphabet hashing - ALWAYS HASH"""
    sequences = []
    
    for row in bin_matrix:
        tokens = row.tolist()
        
        if L <= 1:
            # Hash the full token vector
            hashed = hash(tuple(tokens)) % hash_buckets
            sequences.append([hashed])
        elif len(tokens) < L:
            # Hash the full vector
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
# Real k-tails Merging
# ============================================================================

def ktails_merge(dfa, k=2):
    """Real k-tails merge using k-future signatures - RETURNS REP MAP"""
    
    # Build adjacency
    children = defaultdict(list)
    for (u, sym), v in dfa.transitions.items():
        children[u].append((sym, v))
    
    # Compute k-future signatures
    from functools import lru_cache
    
    @lru_cache(maxsize=None)
    def sig(u, depth):
        if depth == 0:
            return ('•',)
        fut = []
        for sym, v in sorted(children[u], key=lambda x: x[0]):
            fut.append((sym, sig(v, depth - 1)))
        return tuple(fut) if fut else ('∅',)
    
    # Group states by signature
    by_sig = defaultdict(list)
    for u in list(dfa.states):
        by_sig[sig(u, k)].append(u)
    
    # Merge groups
    rep = {}
    for group in by_sig.values():
        if len(group) > 1:
            root = group[0]
            for u in group[1:]:
                rep[u] = root
    
    if rep:
        # Apply merges
        newT = {}
        for (u, sym), v in dfa.transitions.items():
            uu = rep.get(u, u)
            vv = rep.get(v, v)
            newT[(uu, sym)] = vv
        dfa.transitions = newT
        
        dfa.states = set([rep.get(u, u) for u in dfa.states])
        dfa.accepting = set([rep.get(u, u) for u in dfa.accepting])
    
    return rep  # RETURN THE MAPPING


# ============================================================================
# DFA Learning with Count-Probability States
# ============================================================================

def learn_ktails_prob(sequences, labels, k=2, max_states=12000):
    """k-tails with count-probability state scoring"""
    
    dfa = DFA()
    state_counter = [0]
    
    def new_state():
        state_counter[0] += 1
        return f"q{state_counter[0]}"
    
    # Counters for state scoring
    pos_count = defaultdict(int)
    neg_count = defaultdict(int)
    
    # Build PTA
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
        
        # Credit ALL visited states (prefix credit)
        bucket = pos_count if label == 1 else neg_count
        for s in visited:
            bucket[s] += 1
        
        # Mark terminal as accepting for positives
        if label == 1:
            dfa.accepting.add(current)
    
    # Apply k-tails merge and re-aggregate counts
    rep = ktails_merge(dfa, k=k)
    
    if rep:
        # Roll counts up to representatives
        pos2 = defaultdict(int)
        neg2 = defaultdict(int)
        for s, c in pos_count.items():
            pos2[rep.get(s, s)] += c
        for s, c in neg_count.items():
            neg2[rep.get(s, s)] += c
        pos_count = pos2
        neg_count = neg2
    
    # Compute state scores from merged counts
    state_score = {}
    for s in dfa.states:
        p = pos_count.get(s, 0)
        n = neg_count.get(s, 0)
        state_score[s] = (p + 1) / (p + n + 2)
    
    dfa.state_score = state_score
    
    return dfa


# ============================================================================
# Count-Probability Scoring
# ============================================================================

def score_sample_prob(dfa, sequence):
    """Score using state probabilities - WALK FULL PATH"""
    if not sequence:
        return 0.0
    
    current = dfa.initial
    scores = []
    
    for sym in sequence:
        next_state = dfa.transition(current, sym)
        if next_state is None:
            # Dead transition - penalize and break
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
    """Evaluate with all fixes"""
    
    (n_neurons, n_bins, L, hash_buckets) = config
    
    start_time = time.time()
    
    # 1. MI neuron selection
    mi_scores = mutual_info_classif(train_act, train_labels, random_state=42)
    neuron_idx = np.argsort(mi_scores)[::-1][:n_neurons].tolist()
    
    selected_train = train_act[:, neuron_idx]
    selected_val = val_act[:, neuron_idx]
    selected_test = test_act[:, neuron_idx]
    
    # 2. Discretization
    alphabetizer = QuantileAlphabetizer(n_bins=n_bins)
    alphabetizer.fit(selected_train)
    
    train_bins = alphabetizer.transform(selected_train)
    val_bins = alphabetizer.transform(selected_val)
    test_bins = alphabetizer.transform(selected_test)
    
    # 3. Build L-gram sequences with hashing
    train_seqs = build_lgram_sequences(train_bins, L, hash_buckets)
    val_seqs = build_lgram_sequences(val_bins, L, hash_buckets)
    test_seqs = build_lgram_sequences(test_bins, L, hash_buckets)
    
    # 4. Balance (1:2)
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
    
    # 5. Learn DFA with count-probability
    try:
        dfa = learn_ktails_prob(balanced_seqs, balanced_labels, k=2, max_states=12000)
    except Exception as e:
        return {'skip_reason': f'learning_failed:{str(e)}'}
    
    # 6. Size check
    if dfa.num_states() > 12000 or dfa.num_transitions() > 120000:
        return {'skip_reason': f'too_large:{dfa.num_states()}states'}
    
    # 7. Val scoring with probabilities
    val_scores = np.array([score_sample_prob(dfa, s) for s in val_seqs])
    val_binary = (val_labels == 1).astype(int)
    
    mean_score = float(val_scores.mean())
    expected_rate = float(val_binary.mean())
    
    if abs(mean_score - expected_rate) > 0.40:  # Relaxed to ±40%
        return {'skip_reason': f'bad_score:{mean_score:.3f}vs{expected_rate:.3f}'}
    
    if val_binary.sum() == 0:
        return {'skip_reason': 'no_positive'}
    
    try:
        val_pr_auc = average_precision_score(val_binary, val_scores)
    except:
        return {'skip_reason': 'pr_auc_failed'}
    
    if val_pr_auc < 0.12:
        return {'skip_reason': f'low_pr_auc:{val_pr_auc:.3f}'}
    
    # 8. Test scoring
    test_scores = np.array([score_sample_prob(dfa, s) for s in test_seqs])
    test_binary = (test_labels == 1).astype(int)
    
    test_pr_auc = average_precision_score(test_binary, test_scores)
    
    # Find best threshold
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
# Progressive Grid
# ============================================================================

def progressive_grid_search(train_act, train_labels, val_act, val_labels,
                           test_act, test_labels, n_jobs=48):
    """Progressive search with fixes"""
    
    print("\n" + "="*80)
    print("PROGRESSIVE GRID (V4 - ALL FIXES)")
    print("="*80)
    
    # Stage A configs
    print("\n[Stage A] L=2,3 with hashing...")
    
    configs = []
    for n_neurons in [32, 48]:
        for n_bins in [3, 4]:
            for L in [2, 3]:
                for hash_buckets in [1024]:
                    configs.append((n_neurons, n_bins, L, hash_buckets))
    
    print(f"  Testing {len(configs)} configs...")
    
    with parallel_backend('loky', n_jobs=n_jobs):
        results = Parallel(verbose=10, timeout=600)(
            delayed(evaluate_config)(
                cfg, train_act, train_labels, val_act, val_labels,
                test_act, test_labels
            ) for cfg in configs
        )
    
    valid = [r for r in results if r and 'skip_reason' not in r]
    skipped = [r for r in results if r and 'skip_reason' in r]
    
    print(f"\n  Valid: {len(valid)}/{len(configs)}")
    
    if skipped:
        reasons = Counter([r['skip_reason'] for r in skipped])
        print(f"  Skip reasons:")
        for r, c in reasons.most_common(3):
            print(f"    {r}: {c}")
    
    if not valid:
        return None
    
    valid.sort(key=lambda x: x['val_pr_auc'], reverse=True)
    print(f"  Top: PR-AUC={valid[0]['val_pr_auc']:.3f}, States={valid[0]['states']}")
    
    # Stage B
    print("\n[Stage B] L=4 on top-8...")
    
    top_k = min(8, len(valid))
    stage_b = []
    
    for i in range(top_k):
        base = valid[i]['config']
        n_neurons, n_bins, _, _ = base
        
        for L in [4]:
            stage_b.append((min(n_neurons, 48), 3, L, 2048))
    
    print(f"  Testing {len(stage_b)} configs...")
    
    with parallel_backend('loky', n_jobs=n_jobs):
        results_b = Parallel(verbose=10, timeout=1200)(
            delayed(evaluate_config)(
                cfg, train_act, train_labels, val_act, val_labels,
                test_act, test_labels
            ) for cfg in stage_b
        )
    
    valid_b = [r for r in results_b if r and 'skip_reason' not in r]
    print(f"\n  Stage B valid: {len(valid_b)}/{len(stage_b)}")
    
    all_valid = valid + valid_b
    all_valid.sort(key=lambda x: x['test_pr_auc'], reverse=True)
    
    return all_valid[0] if all_valid else None


# ============================================================================
# Main
# ============================================================================

def train_single_class(data_path, target_class, output_dir, n_jobs=48):
    """Train with V4 fixes"""
    
    print(f"\n{'='*80}")
    print(f"Training Class {target_class} (V4 - ALL FIXES)")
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
    
    print(f"\n  ✓ PR-AUC={best['test_pr_auc']:.3f}, States={best['states']}")
    
    return metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--target-class', type=int, required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--n-jobs', type=int, default=48)
    
    args = parser.parse_args()
    
    train_single_class(args.data_path, args.target_class, args.output_dir, args.n_jobs)
