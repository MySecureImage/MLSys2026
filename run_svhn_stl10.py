#!/usr/bin/env python3
"""
RUN SVHN AND STL-10 COMPLETE EVALUATION

For each dataset:
1. Train all 10 classes (complete_cifar10_evaluation.py)
2. Run MLSys evaluation suite (baselines + ablations)
3. Run complete experiments (seeds, null, set-cover, sensitivity, entropy, hybrid)

Datasets:
- SVHN: 95% CNN acc, 50k train, 26k test
- STL-10: 66% CNN acc, 5k train, 8k test (hardest!)
"""

import subprocess
import sys
from pathlib import Path
import time
import json

def run_dataset(dataset_name, data_path):
    """Run complete pipeline for one dataset"""
    
    print("\n" + "="*80)
    print(f"DATASET: {dataset_name.upper()}")
    print("="*80)
    
    output_base = f'results/{dataset_name.upper()}'
    
    # Step 1: Train all 10 classes
    print(f"\n[STEP 1] Training all 10 classes for {dataset_name}...")
    print(f"Expected time: ~30 minutes")
    
    cmd1 = [
        'python3', 'complete_cifar10_evaluation.py',
        '--data-path', data_path,
        '--output-dir', f'{output_base}_COMPLETE'
    ]
    
    # Modify the script call to accept data path
    # We need to edit complete_cifar10_evaluation.py first
    
    # Actually, let's just run it inline
    print(f"  Running: Train all classes...")
    start = time.time()
    
    # Import and run
    sys.path.insert(0, '.')
    from complete_cifar10_evaluation import (
        train_single_class, evaluate_method1_per_class, evaluate_method2_multiclass
    )
    
    # Train all 10 classes
    all_metrics = []
    for target_class in range(10):
        print(f"\n  Training class {target_class}...")
        metrics = train_single_class(
            data_path=data_path,
            target_class=target_class,
            output_dir=f'{output_base}_COMPLETE',
            n_jobs=48
        )
        if metrics:
            all_metrics.append(metrics)
    
    # Method 1 & 2 evaluation
    print(f"\n  Evaluating Method 1 (per-class)...")
    method1_results = evaluate_method1_per_class(f'{output_base}_COMPLETE', data_path)
    
    print(f"\n  Evaluating Method 2 (multiclass)...")
    method2_results = evaluate_method2_multiclass(f'{output_base}_COMPLETE', data_path)
    
    # Save results
    final_results = {
        'dataset': dataset_name,
        'training_summary': all_metrics,
        'method1_per_class': method1_results,
        'method2_multiclass': method2_results
    }
    
    output_file = Path(f'{output_base}_COMPLETE') / 'final_results.json'
    with open(output_file, 'w') as f:
        json.dump(final_results, f, indent=2)
    
    elapsed1 = time.time() - start
    print(f"\n  ✓ Step 1 complete: {elapsed1/60:.1f} minutes")
    
    # Step 2: MLSys evaluation (baselines + ablations)
    print(f"\n[STEP 2] MLSys evaluation for {dataset_name}...")
    print(f"Expected time: ~20 minutes")
    
    start = time.time()
    
    from mlsys_evaluation_suite_complete import run_complete_mlsys_evaluation
    
    run_complete_mlsys_evaluation(
        dfa_results_dir=f'{output_base}_COMPLETE',
        data_path=data_path,
        output_dir=f'{output_base}_MLSYS_EVAL'
    )
    
    elapsed2 = time.time() - start
    print(f"\n  ✓ Step 2 complete: {elapsed2/60:.1f} minutes")
    
    # Step 3: Complete experiments (seeds, null, set-cover, etc.)
    print(f"\n[STEP 3] Complete experiments for {dataset_name}...")
    print(f"Expected time: ~3-4 hours")
    
    start = time.time()
    
    from complete_experiments import (
        seed_stability_analysis, null_model_check, setcover_experiment,
        sensitivity_sweep, entropy_analysis, hybrid_model_experiment
    )
    
    test_classes = [1, 3, 6]  # Representative classes
    
    all_exp_results = {}
    
    # Exp 1: Seed stability
    print("\n  [Exp 1] Seed stability...")
    all_exp_results['seed_stability'] = seed_stability_analysis(
        data_path, test_classes, n_seeds=5,
        output_dir=f'{output_base}_SEED_STABILITY'
    )
    
    # Exp 2: Null model
    print("\n  [Exp 2] Null model...")
    all_exp_results['null_model'] = {}
    for c in test_classes:
        result = null_model_check(data_path, c, output_dir=f'{output_base}_NULL_MODEL')
        if result:
            all_exp_results['null_model'][f'class_{c}'] = result
    
    # Exp 3: Set-cover
    print("\n  [Exp 3] Set-cover...")
    all_exp_results['setcover'] = setcover_experiment(
        data_path, test_classes, output_dir=f'{output_base}_SET_COVER'
    )
    
    # Exp 4: Sensitivity
    print("\n  [Exp 4] Sensitivity...")
    all_exp_results['sensitivity'] = {}
    for c in test_classes:
        all_exp_results['sensitivity'][f'class_{c}'] = sensitivity_sweep(
            data_path, c, output_dir=f'{output_base}_SENSITIVITY'
        )
    
    # Exp 5: Entropy
    print("\n  [Exp 5] Entropy...")
    all_exp_results['entropy'] = entropy_analysis(
        f'{output_base}_COMPLETE', output_dir=f'{output_base}_ENTROPY'
    )
    
    # Exp 6: Hybrid
    print("\n  [Exp 6] Hybrid model...")
    all_exp_results['hybrid'] = {}
    for c in test_classes:
        result = hybrid_model_experiment(
            f'{output_base}_COMPLETE', data_path, c,
            output_dir=f'{output_base}_HYBRID'
        )
        if result:
            all_exp_results['hybrid'][f'class_{c}'] = result
    
    # Save all experiments
    with open(f'results/{dataset_name.upper()}_COMPLETE_EXPERIMENTS.json', 'w') as f:
        json.dump(all_exp_results, f, indent=2)
    
    elapsed3 = time.time() - start
    print(f"\n  ✓ Step 3 complete: {elapsed3/60:.1f} minutes")
    
    total_time = elapsed1 + elapsed2 + elapsed3
    print(f"\n{'='*80}")
    print(f"{dataset_name.upper()} COMPLETE!")
    print(f"{'='*80}")
    print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.1f} hours)")
    
    if method1_results:
        print(f"\nResults:")
        print(f"  Macro PR-AUC: {method1_results['macro_pr_auc']:.3f}")
        print(f"  Micro PR-AUC: {method1_results['micro_pr_auc']:.3f}")
    if method2_results:
        print(f"  Accuracy: {method2_results['accuracy']:.3f}")
        print(f"  Macro F1: {method2_results['macro_f1']:.3f}")
    
    return {
        'dataset': dataset_name,
        'time_minutes': total_time / 60,
        'method1': method1_results,
        'method2': method2_results
    }


def main():
    """Run SVHN and STL-10"""
    
    print("="*80)
    print("MULTI-DATASET EVALUATION: SVHN + STL-10")
    print("="*80)
    
    datasets = [
        ('svhn', 'pretrained_models/svhn_seed0_data.pkl'),
        ('stl10', 'pretrained_models/stl10_seed0_data.pkl')
    ]
    
    summary = []
    
    for dataset_name, data_path in datasets:
        result = run_dataset(dataset_name, data_path)
        summary.append(result)
    
    # Final summary
    print("\n" + "="*80)
    print("ALL DATASETS COMPLETE!")
    print("="*80)
    
    for res in summary:
        print(f"\n{res['dataset'].upper()}:")
        print(f"  Time: {res['time_minutes']:.1f} minutes")
        if res['method1']:
            print(f"  Macro PR-AUC: {res['method1']['macro_pr_auc']:.3f}")
        if res['method2']:
            print(f"  Accuracy: {res['method2']['accuracy']:.3f}")
    
    # Save summary
    with open('results/MULTI_DATASET_SUMMARY.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary saved to: results/MULTI_DATASET_SUMMARY.json")


if __name__ == '__main__':
    main()
