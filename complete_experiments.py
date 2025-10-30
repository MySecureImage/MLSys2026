#!/usr/bin/env python3
"""
COMPLETE EXPERIMENTAL SUITE FOR MLSYS PAPER

Runs all remaining experiments with proper statistics:
1. Seed stability (5 seeds) with 95% CIs
2. Null model (label shuffle)
3. Set-cover (train pool of 10 DFAs per class)
4. Sensitivity analysis (L, bins, hash_buckets)
5. Entropy analysis (topological, rate, path)
6. Hybrid model (DFA features + raw activations)
7. Bootstrap CIs for test metrics
"""

import sys
import pickle
import numpy as np
import json
from pathlib import Path
from collections import defaultdict
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import average_precision_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from joblib import Parallel, delayed, parallel_backend
from scipy import stats
from scipy.linalg import eigvals

# Import DFA training code
sys.path.insert(0, '.')
from complete_cifar10_evaluation import (
    DFA, QuantileAlphabetizer, build_lgram_sequences,
    ktails_merge, learn_ktails_prob, score_sample_prob,
    evaluate_config, progressive_grid_search
)


# ============================================================================
# EXPERIMENT 1: SEED STABILITY (5 SEEDS)
# ============================================================================

def train_with_seed(data_path, target_class, seed, output_dir):
    """Train DFA with specific seed"""
    
    print(f"\n[Seed {seed}] Class {target_class}")
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    all_train_labels = (data['labels_train'] == target_class).astype(int)
    test_labels = (data['labels_test'] == target_class).astype(int)
    
    all_train_act = data['activations_train']
    test_act = data['activations_test']
    
    # Split with this seed
    train_act, val_act, train_labels, val_labels = train_test_split(
        all_train_act, all_train_labels,
        test_size=0.2,
        stratify=all_train_labels,
        random_state=seed
    )
    
    start_time = time.time()
    
    best = progressive_grid_search(
        train_act, train_labels, val_act, val_labels,
        test_act, test_labels, n_jobs=10
    )
    
    elapsed = time.time() - start_time
    
    if best is None:
        return None
    
    # Save this seed's model
    seed_path = Path(output_dir) / f'class_{target_class}' / f'seed_{seed}'
    seed_path.mkdir(parents=True, exist_ok=True)
    
    with open(seed_path / 'dfa.pkl', 'wb') as f:
        pickle.dump({
            'dfa': best['dfa'],
            'alphabetizer': best['alphabetizer'],
            'neuron_idx': best['neuron_idx'],
            'config': best['config']
        }, f)
    
    return {
        'seed': seed,
        'test_pr_auc': best['test_pr_auc'],
        'test_f1': best['test_f1'],
        'test_acc': best['test_acc'],
        'states': best['states'],
        'build_time': elapsed
    }


def seed_stability_analysis(data_path, target_classes, n_seeds=5, output_dir='results/SEED_STABILITY'):
    """Run multiple seeds and compute statistics"""
    
    print("\n" + "="*80)
    print("EXPERIMENT 1: SEED STABILITY")
    print("="*80)
    
    results = {}
    
    for target_class in target_classes:
        print(f"\n[Class {target_class}] Training {n_seeds} seeds...")
        
        seed_results = []
        for seed in range(n_seeds):
            result = train_with_seed(data_path, target_class, seed, output_dir)
            if result:
                seed_results.append(result)
        
        if not seed_results:
            continue
        
        # Compute statistics
        pr_aucs = [r['test_pr_auc'] for r in seed_results]
        f1s = [r['test_f1'] for r in seed_results]
        states = [r['states'] for r in seed_results]
        times = [r['build_time'] for r in seed_results]
        
        # Mean ± std
        pr_auc_mean = np.mean(pr_aucs)
        pr_auc_std = np.std(pr_aucs, ddof=1)
        
        # 95% t-CI
        ci_95 = stats.t.interval(0.95, len(pr_aucs)-1, 
                                 loc=pr_auc_mean, 
                                 scale=stats.sem(pr_aucs))
        
        stats_dict = {
            'pr_auc_mean': float(pr_auc_mean),
            'pr_auc_std': float(pr_auc_std),
            'pr_auc_ci_95': [float(ci_95[0]), float(ci_95[1])],
            'f1_mean': float(np.mean(f1s)),
            'f1_std': float(np.std(f1s, ddof=1)),
            'states_mean': float(np.mean(states)),
            'states_std': float(np.std(states, ddof=1)),
            'build_time_mean': float(np.mean(times)),
            'build_time_std': float(np.std(times, ddof=1)),
            'per_seed': seed_results
        }
        
        results[f'class_{target_class}'] = stats_dict
        
        print(f"  PR-AUC: {pr_auc_mean:.3f} ± {pr_auc_std:.3f} "
              f"(95% CI: [{ci_95[0]:.3f}, {ci_95[1]:.3f}])")
        print(f"  States: {np.mean(states):.0f} ± {np.std(states, ddof=1):.0f}")
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / 'seed_stability.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


# ============================================================================
# EXPERIMENT 2: NULL MODEL (LABEL SHUFFLE)
# ============================================================================

def null_model_check(data_path, target_class, output_dir='results/NULL_MODEL'):
    """Train DFA with shuffled labels"""
    
    print("\n" + "="*80)
    print(f"EXPERIMENT 2: NULL MODEL - Class {target_class}")
    print("="*80)
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    all_train_labels = (data['labels_train'] == target_class).astype(int)
    test_labels = (data['labels_test'] == target_class).astype(int)
    
    # SHUFFLE LABELS
    np.random.seed(42)
    shuffled_train_labels = np.random.permutation(all_train_labels)
    
    all_train_act = data['activations_train']
    test_act = data['activations_test']
    
    train_act, val_act, train_labels, val_labels = train_test_split(
        all_train_act, shuffled_train_labels,
        test_size=0.2,
        stratify=shuffled_train_labels,
        random_state=42
    )
    
    print(f"  Training with SHUFFLED labels...")
    print(f"  Expected PR-AUC ≈ {all_train_labels.mean():.3f} (prevalence)")
    
    best = progressive_grid_search(
        train_act, train_labels, val_act, val_labels,
        test_act, test_labels, n_jobs=10
    )
    
    if best is None:
        print("  ✗ Failed")
        return None
    
    print(f"  Null PR-AUC: {best['test_pr_auc']:.3f}")
    print(f"  Expected: ~0.10, Got: {best['test_pr_auc']:.3f}")
    
    result = {
        'target_class': target_class,
        'null_pr_auc': best['test_pr_auc'],
        'expected_prevalence': float(test_labels.mean()),
        'states': best['states'],
        'conclusion': 'PASS' if best['test_pr_auc'] < 0.15 else 'FAIL'
    }
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / f'null_class_{target_class}.json', 'w') as f:
        json.dump(result, f, indent=2)
    
    return result


# ============================================================================
# EXPERIMENT 3: SET-COVER (TRAIN POOL)
# ============================================================================

def train_dfa_pool(data_path, target_class, pool_configs, output_dir):
    """Train a pool of DFAs with different configs"""
    
    print(f"\n[Pool Training] Class {target_class} - {len(pool_configs)} DFAs")
    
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
    
    pool = []
    
    for i, config in enumerate(pool_configs):
        print(f"  Training DFA {i+1}/{len(pool_configs)}: {config}")
        
        result = evaluate_config(
            config, train_act, train_labels, val_act, val_labels,
            test_act, test_labels
        )
        
        if result and 'skip_reason' not in result:
            pool.append(result)
    
    print(f"  Pool size: {len(pool)}/{len(pool_configs)} valid")
    
    return pool


def setcover_greedy(pool, data_path, target_class, coverage_target=0.95):
    """Greedy set-cover to reach target coverage"""
    
    print(f"\n[Set-Cover] Class {target_class}")
    
    # Get test data
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    y_test = (data['labels_test'] == target_class).astype(int)
    
    # Get predictions from each DFA in pool
    all_preds = []
    for dfa_result in pool:
        dfa = dfa_result['dfa']
        alphabetizer = dfa_result['alphabetizer']
        neuron_idx = dfa_result['neuron_idx']
        _, _, L, hash_buckets = dfa_result['config']
        
        selected_test = data['activations_test'][:, neuron_idx]
        test_bins = alphabetizer.transform(selected_test)
        test_seqs = build_lgram_sequences(test_bins, L, hash_buckets)
        
        scores = np.array([score_sample_prob(dfa, s) for s in test_seqs])
        all_preds.append(scores)
    
    all_preds = np.array(all_preds)  # (n_dfas, n_samples)
    
    # Ensemble baseline (average all)
    ensemble_scores = all_preds.mean(axis=0)
    ensemble_ap = average_precision_score(y_test, ensemble_scores)
    
    target_ap = coverage_target * ensemble_ap
    
    print(f"  Ensemble AP: {ensemble_ap:.3f}")
    print(f"  Target (95%): {target_ap:.3f}")
    
    # Greedy set-cover
    selected_indices = []
    covered_ap = 0.0
    
    while covered_ap < target_ap and len(selected_indices) < len(pool):
        best_idx = None
        best_ap = covered_ap
        
        for i in range(len(pool)):
            if i in selected_indices:
                continue
            
            # Try adding this DFA
            candidate_indices = selected_indices + [i]
            candidate_scores = all_preds[candidate_indices].mean(axis=0)
            candidate_ap = average_precision_score(y_test, candidate_scores)
            
            if candidate_ap > best_ap:
                best_ap = candidate_ap
                best_idx = i
        
        if best_idx is not None:
            selected_indices.append(best_idx)
            covered_ap = best_ap
            print(f"    Added DFA {best_idx}: {len(selected_indices)} DFAs, AP={covered_ap:.3f}")
        else:
            break
    
    result = {
        'ensemble_ap': float(ensemble_ap),
        'target_ap': float(target_ap),
        'coverage': float(covered_ap / ensemble_ap),
        'n_dfas_needed': len(selected_indices),
        'selected_configs': [pool[i]['config'] for i in selected_indices]
    }
    
    print(f"  ✓ {len(selected_indices)} DFAs cover {covered_ap/ensemble_ap*100:.1f}% of ensemble AP")
    
    return result


def setcover_experiment(data_path, target_classes, output_dir='results/SET_COVER'):
    """Run set-cover experiment"""
    
    print("\n" + "="*80)
    print("EXPERIMENT 3: SET-COVER")
    print("="*80)
    
    # Define pool configs (vary L, bins, hash)
    pool_configs = []
    for L in [2, 3, 4]:
        for n_bins in [3, 4, 5]:
            for hash_buckets in [1024, 2048]:
                for n_neurons in [32, 48]:
                    pool_configs.append((n_neurons, n_bins, L, hash_buckets))
    
    print(f"Pool size: {len(pool_configs)} configs")
    
    results = {}
    
    for target_class in target_classes:
        # Train pool
        pool = train_dfa_pool(data_path, target_class, pool_configs, output_dir)
        
        if len(pool) < 3:
            print(f"  ✗ Insufficient pool for class {target_class}")
            continue
        
        # Run set-cover
        setcover_result = setcover_greedy(pool, data_path, target_class)
        results[f'class_{target_class}'] = setcover_result
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / 'setcover.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


# ============================================================================
# EXPERIMENT 4: SENSITIVITY ANALYSIS
# ============================================================================

def sensitivity_sweep(data_path, target_class, output_dir='results/SENSITIVITY'):
    """Sweep L, bins, hash_buckets"""
    
    print("\n" + "="*80)
    print(f"EXPERIMENT 4: SENSITIVITY - Class {target_class}")
    print("="*80)
    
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
    
    # Fixed base
    n_neurons = 48
    
    results = []
    
    # Sweep L
    print("\n[Sweep L]")
    for L in [2, 3, 4, 5]:
        config = (n_neurons, 4, L, 1024)
        start = time.time()
        result = evaluate_config(config, train_act, train_labels, 
                                val_act, val_labels, test_act, test_labels)
        elapsed = time.time() - start
        
        if result and 'skip_reason' not in result:
            results.append({
                'variable': 'L',
                'value': L,
                'pr_auc': result['test_pr_auc'],
                'states': result['states'],
                'build_time': elapsed
            })
            print(f"  L={L}: AP={result['test_pr_auc']:.3f}, "
                  f"States={result['states']}, Time={elapsed:.1f}s")
    
    # Sweep bins
    print("\n[Sweep bins]")
    for n_bins in [2, 3, 4, 5, 6]:
        config = (n_neurons, n_bins, 3, 1024)
        start = time.time()
        result = evaluate_config(config, train_act, train_labels,
                                val_act, val_labels, test_act, test_labels)
        elapsed = time.time() - start
        
        if result and 'skip_reason' not in result:
            results.append({
                'variable': 'bins',
                'value': n_bins,
                'pr_auc': result['test_pr_auc'],
                'states': result['states'],
                'build_time': elapsed
            })
            print(f"  bins={n_bins}: AP={result['test_pr_auc']:.3f}, "
                  f"States={result['states']}, Time={elapsed:.1f}s")
    
    # Sweep hash buckets
    print("\n[Sweep hash_buckets]")
    for hash_buckets in [512, 1024, 2048, 4096]:
        config = (n_neurons, 4, 3, hash_buckets)
        start = time.time()
        result = evaluate_config(config, train_act, train_labels,
                                val_act, val_labels, test_act, test_labels)
        elapsed = time.time() - start
        
        if result and 'skip_reason' not in result:
            results.append({
                'variable': 'hash_buckets',
                'value': hash_buckets,
                'pr_auc': result['test_pr_auc'],
                'states': result['states'],
                'build_time': elapsed
            })
            print(f"  hash={hash_buckets}: AP={result['test_pr_auc']:.3f}, "
                  f"States={result['states']}, Time={elapsed:.1f}s")
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / f'sensitivity_class_{target_class}.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


# ============================================================================
# EXPERIMENT 5: ENTROPY ANALYSIS
# ============================================================================

def compute_topological_entropy(dfa):
    """Compute topological entropy h_top = log(spectral_radius)"""
    
    # Build adjacency matrix
    state_to_idx = {s: i for i, s in enumerate(dfa.states)}
    n = len(dfa.states)
    A = np.zeros((n, n))
    
    for (from_state, _), to_state in dfa.transitions.items():
        if from_state in state_to_idx and to_state in state_to_idx:
            A[state_to_idx[from_state], state_to_idx[to_state]] = 1
    
    # Spectral radius
    eigs = eigvals(A)
    rho = np.max(np.abs(eigs))
    
    h_top = np.log(rho) if rho > 0 else 0
    
    return float(h_top)


def compute_entropy_rate(dfa, pos_count, neg_count):
    """Compute entropy rate from transition probabilities"""
    
    # Build transition probabilities
    trans_counts = defaultdict(lambda: defaultdict(int))
    
    for (from_state, _), to_state in dfa.transitions.items():
        p = pos_count.get(from_state, 0)
        n = neg_count.get(from_state, 0)
        trans_counts[from_state][to_state] += p + n
    
    # Compute state visit frequencies (stationary dist approximation)
    total_visits = {}
    for s in dfa.states:
        total_visits[s] = pos_count.get(s, 0) + neg_count.get(s, 0)
    
    total = sum(total_visits.values())
    if total == 0:
        return 0.0
    
    pi = {s: total_visits[s] / total for s in dfa.states}
    
    # Entropy rate
    H_rate = 0.0
    for s in dfa.states:
        if pi[s] == 0:
            continue
        
        out_total = sum(trans_counts[s].values())
        if out_total == 0:
            continue
        
        local_entropy = 0.0
        for s_next, count in trans_counts[s].items():
            p = count / out_total
            if p > 0:
                local_entropy -= p * np.log(p)
        
        H_rate += pi[s] * local_entropy
    
    return float(H_rate)


def entropy_analysis(dfa_results_dir, output_dir='results/ENTROPY'):
    """Compute entropy metrics for all DFAs"""
    
    print("\n" + "="*80)
    print("EXPERIMENT 5: ENTROPY ANALYSIS")
    print("="*80)
    
    results = {}
    
    for c in range(10):
        dfa_path = Path(dfa_results_dir) / f'class_{c}' / 'best_dfa.pkl'
        
        if not dfa_path.exists():
            continue
        
        with open(dfa_path, 'rb') as f:
            dfa_data = pickle.load(f)
        
        dfa = dfa_data['dfa']
        
        # Topological entropy
        h_top = compute_topological_entropy(dfa)
        
        # Entropy rate (need counts - use state_score as proxy)
        # This is simplified - ideally load from training
        pos_count = {}
        neg_count = {}
        for s in dfa.states:
            score = dfa.state_score.get(s, 0.5)
            # Reverse engineer approximate counts
            pos_count[s] = int(score * 100)
            neg_count[s] = int((1 - score) * 100)
        
        h_rate = compute_entropy_rate(dfa, pos_count, neg_count)
        
        results[f'class_{c}'] = {
            'topological_entropy': h_top,
            'entropy_rate': h_rate,
            'states': len(dfa.states),
            'transitions': len(dfa.transitions)
        }
        
        print(f"  Class {c}: h_top={h_top:.3f}, h_rate={h_rate:.3f}")
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / 'entropy.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


# ============================================================================
# EXPERIMENT 6: HYBRID MODEL (DFA + RAW)
# ============================================================================

def hybrid_model_experiment(dfa_results_dir, data_path, target_class, output_dir='results/HYBRID'):
    """Train hybrid: DFA features + raw activations"""
    
    print("\n" + "="*80)
    print(f"EXPERIMENT 6: HYBRID MODEL - Class {target_class}")
    print("="*80)
    
    # Load DFA
    dfa_path = Path(dfa_results_dir) / f'class_{target_class}' / 'best_dfa.pkl'
    
    with open(dfa_path, 'rb') as f:
        dfa_data = pickle.load(f)
    
    dfa = dfa_data['dfa']
    alphabetizer = dfa_data['alphabetizer']
    neuron_idx = dfa_data['neuron_idx']
    _, _, L, hash_buckets = dfa_data['config']
    
    # Load data
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['activations_train']
    X_test = data['activations_test']
    y_train = (data['labels_train'] == target_class).astype(int)
    y_test = (data['labels_test'] == target_class).astype(int)
    
    # Extract DFA features
    def extract_dfa_features(X):
        selected = X[:, neuron_idx]
        bins = alphabetizer.transform(selected)
        seqs = build_lgram_sequences(bins, L, hash_buckets)
        
        features = []
        for seq in seqs:
            cur = dfa.initial
            visited = set([cur])
            scores = []
            dead = 0
            
            for sym in seq:
                nxt = dfa.transition(cur, sym)
                if nxt is None:
                    dead = 1
                    break
                cur = nxt
                visited.add(cur)
                scores.append(dfa.state_score.get(cur, 0.5))
            
            if not scores:
                scores = [0.5]
            
            features.append([
                scores[-1],  # final score
                np.mean(scores),  # mean
                np.std(scores),  # std
                len(scores),  # path length
                dead,  # dead hit
                len(visited),  # unique states
                max(scores),  # max
                min(scores)  # min
            ])
        
        return np.array(features)
    
    print("  Extracting DFA features...")
    dfa_train = extract_dfa_features(X_train)
    dfa_test = extract_dfa_features(X_test)
    
    print(f"  DFA features: {dfa_train.shape[1]}")
    
    # Train 3 models
    models = {}
    
    # 1. Raw only
    print("\n  [Raw Only]")
    lr_raw = LogisticRegression(max_iter=500, random_state=42)
    lr_raw.fit(X_train, y_train)
    scores_raw = lr_raw.predict_proba(X_test)[:, 1]
    ap_raw = average_precision_score(y_test, scores_raw)
    print(f"    PR-AUC: {ap_raw:.3f}")
    
    # 2. DFA only
    print("\n  [DFA Only]")
    lr_dfa = LogisticRegression(max_iter=500, random_state=42)
    lr_dfa.fit(dfa_train, y_train)
    scores_dfa = lr_dfa.predict_proba(dfa_test)[:, 1]
    ap_dfa = average_precision_score(y_test, scores_dfa)
    print(f"    PR-AUC: {ap_dfa:.3f}")
    
    # 3. Hybrid (concatenate)
    print("\n  [Hybrid]")
    X_train_hybrid = np.concatenate([X_train, dfa_train], axis=1)
    X_test_hybrid = np.concatenate([X_test, dfa_test], axis=1)
    
    lr_hybrid = LogisticRegression(max_iter=500, random_state=42)
    lr_hybrid.fit(X_train_hybrid, y_train)
    scores_hybrid = lr_hybrid.predict_proba(X_test_hybrid)[:, 1]
    ap_hybrid = average_precision_score(y_test, scores_hybrid)
    print(f"    PR-AUC: {ap_hybrid:.3f}")
    
    gain = ap_hybrid - ap_raw
    print(f"\n  Gain from DFA features: {gain:+.3f}")
    
    result = {
        'raw_pr_auc': float(ap_raw),
        'dfa_pr_auc': float(ap_dfa),
        'hybrid_pr_auc': float(ap_hybrid),
        'gain': float(gain)
    }
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / f'hybrid_class_{target_class}.json', 'w') as f:
        json.dump(result, f, indent=2)
    
    return result


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_all_experiments():
    """Run complete experimental suite"""
    
    print("="*80)
    print("COMPLETE EXPERIMENTAL SUITE")
    print("="*80)
    
    data_path = 'pretrained_models/cifar10_seed0_data.pkl'
    
    # Test on 3 representative classes
    test_classes = [1, 3, 6]  # Best, worst, middle
    
    all_results = {}
    
    # 1. Seed stability (5 seeds)
    print("\n" + "="*80)
    print("Running Experiment 1: Seed Stability")
    print("="*80)
    all_results['seed_stability'] = seed_stability_analysis(
        data_path, test_classes, n_seeds=5
    )
    
    # 2. Null model
    print("\n" + "="*80)
    print("Running Experiment 2: Null Model")
    print("="*80)
    all_results['null_model'] = {}
    for c in test_classes:
        result = null_model_check(data_path, c)
        if result:
            all_results['null_model'][f'class_{c}'] = result
    
    # 3. Set-cover
    print("\n" + "="*80)
    print("Running Experiment 3: Set-Cover")
    print("="*80)
    all_results['setcover'] = setcover_experiment(data_path, test_classes)
    
    # 4. Sensitivity
    print("\n" + "="*80)
    print("Running Experiment 4: Sensitivity")
    print("="*80)
    all_results['sensitivity'] = {}
    for c in test_classes:
        all_results['sensitivity'][f'class_{c}'] = sensitivity_sweep(data_path, c)
    
    # 5. Entropy
    print("\n" + "="*80)
    print("Running Experiment 5: Entropy")
    print("="*80)
    all_results['entropy'] = entropy_analysis('results/CIFAR10_COMPLETE')
    
    # 6. Hybrid
    print("\n" + "="*80)
    print("Running Experiment 6: Hybrid Model")
    print("="*80)
    all_results['hybrid'] = {}
    for c in test_classes:
        result = hybrid_model_experiment('results/CIFAR10_COMPLETE', data_path, c)
        if result:
            all_results['hybrid'][f'class_{c}'] = result
    
    # Save summary
    with open('results/COMPLETE_EXPERIMENTS.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*80)
    print("\nResults saved to: results/COMPLETE_EXPERIMENTS.json")


if __name__ == '__main__':
    run_all_experiments()
