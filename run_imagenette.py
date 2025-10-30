#!/usr/bin/env python3
"""
RUN IMAGENETTE COMPLETE EVALUATION

ImageNette: 82% CNN accuracy, 9,469 train, 3,925 test
Subset of ImageNet with 10 classes

Runs complete pipeline:
1. Train all 10 classes
2. MLSys evaluation (baselines + ablations)
3. Complete experiments (seeds, null, set-cover, etc.)
"""

import subprocess
import sys
from pathlib import Path
import time
import json
import pickle
import numpy as np

# Import all needed functions
sys.path.insert(0, '.')
from complete_cifar10_evaluation import (
    train_single_class, evaluate_method1_per_class, evaluate_method2_multiclass
)
from mlsys_evaluation_suite_complete import run_complete_mlsys_evaluation
from complete_experiments import (
    seed_stability_analysis, null_model_check, setcover_experiment,
    sensitivity_sweep, entropy_analysis, hybrid_model_experiment
)


def run_imagenette():
    """Run complete pipeline for ImageNette"""
    
    dataset_name = 'imagenette'
    data_path = 'pretrained_models/imagenette_seed0_data.pkl'
    
    print("="*80)
    print("IMAGENETTE COMPLETE EVALUATION")
    print("="*80)
    
    # Check dataset
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"\nDataset Info:")
    print(f"  Train: {data['activations_train'].shape}")
    print(f"  Test: {data['activations_test'].shape}")
    print(f"  CNN Accuracy: {data['metadata']['cnn_acc']:.2f}%")
    print(f"  Classes: 10")
    
    output_base = 'results/IMAGENETTE'
    
    # ========================================================================
    # STEP 1: Train all 10 classes
    # ========================================================================
    
    print("\n" + "="*80)
    print("[STEP 1] Training all 10 classes")
    print("="*80)
    print("Expected time: ~20 minutes")
    
    start = time.time()
    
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
    
    # Evaluate
    print(f"\n  Evaluating Method 1 (per-class PR-AUC)...")
    method1_results = evaluate_method1_per_class(f'{output_base}_COMPLETE', data_path)
    
    print(f"\n  Evaluating Method 2 (multiclass accuracy)...")
    method2_results = evaluate_method2_multiclass(f'{output_base}_COMPLETE', data_path)
    
    # Save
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
    
    # Print results
    if method1_results:
        print(f"\n  Method 1 Results:")
        print(f"    Macro PR-AUC: {method1_results['macro_pr_auc']:.3f}")
        print(f"    Micro PR-AUC: {method1_results['micro_pr_auc']:.3f}")
    
    if method2_results:
        print(f"\n  Method 2 Results:")
        print(f"    Accuracy: {method2_results['accuracy']:.3f}")
        print(f"    Macro F1: {method2_results['macro_f1']:.3f}")
    
    # ========================================================================
    # STEP 2: MLSys Evaluation
    # ========================================================================
    
    print("\n" + "="*80)
    print("[STEP 2] MLSys Evaluation")
    print("="*80)
    print("Expected time: ~15 minutes")
    
    start = time.time()
    
    run_complete_mlsys_evaluation(
        dfa_results_dir=f'{output_base}_COMPLETE',
        data_path=data_path,
        output_dir=f'{output_base}_MLSYS_EVAL'
    )
    
    elapsed2 = time.time() - start
    print(f"\n  ✓ Step 2 complete: {elapsed2/60:.1f} minutes")
    
    # ========================================================================
    # STEP 3: Complete Experiments
    # ========================================================================
    
    print("\n" + "="*80)
    print("[STEP 3] Complete Experiments")
    print("="*80)
    print("Expected time: ~25 minutes")
    
    start = time.time()
    
    test_classes = [1, 3, 6]  # Representative classes
    all_exp_results = {}
    
    # Exp 1: Seed stability (5 seeds)
    print("\n  [Exp 1] Seed stability (5 seeds)...")
    all_exp_results['seed_stability'] = seed_stability_analysis(
        data_path, test_classes, n_seeds=5,
        output_dir=f'{output_base}_SEED_STABILITY'
    )
    
    # Exp 2: Null model
    print("\n  [Exp 2] Null model (label shuffle)...")
    all_exp_results['null_model'] = {}
    for c in test_classes:
        result = null_model_check(data_path, c, output_dir=f'{output_base}_NULL_MODEL')
        if result:
            all_exp_results['null_model'][f'class_{c}'] = result
    
    # Exp 3: Set-cover
    print("\n  [Exp 3] Set-cover (ensemble)...")
    all_exp_results['setcover'] = setcover_experiment(
        data_path, test_classes, output_dir=f'{output_base}_SET_COVER'
    )
    
    # Exp 4: Sensitivity
    print("\n  [Exp 4] Sensitivity analysis...")
    all_exp_results['sensitivity'] = {}
    for c in test_classes:
        all_exp_results['sensitivity'][f'class_{c}'] = sensitivity_sweep(
            data_path, c, output_dir=f'{output_base}_SENSITIVITY'
        )
    
    # Exp 5: Entropy
    print("\n  [Exp 5] Entropy analysis...")
    all_exp_results['entropy'] = entropy_analysis(
        f'{output_base}_COMPLETE', output_dir=f'{output_base}_ENTROPY'
    )
    
    # Exp 6: Hybrid
    print("\n  [Exp 6] Hybrid model (DFA + raw)...")
    all_exp_results['hybrid'] = {}
    for c in test_classes:
        result = hybrid_model_experiment(
            f'{output_base}_COMPLETE', data_path, c,
            output_dir=f'{output_base}_HYBRID'
        )
        if result:
            all_exp_results['hybrid'][f'class_{c}'] = result
    
    # Save all experiments
    with open(f'results/IMAGENETTE_COMPLETE_EXPERIMENTS.json', 'w') as f:
        json.dump(all_exp_results, f, indent=2)
    
    elapsed3 = time.time() - start
    print(f"\n  ✓ Step 3 complete: {elapsed3/60:.1f} minutes")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    
    total_time = elapsed1 + elapsed2 + elapsed3
    
    print("\n" + "="*80)
    print("IMAGENETTE COMPLETE!")
    print("="*80)
    print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    
    print(f"\nResults:")
    if method1_results:
        print(f"  Macro PR-AUC: {method1_results['macro_pr_auc']:.3f}")
        print(f"  Micro PR-AUC: {method1_results['micro_pr_auc']:.3f}")
    if method2_results:
        print(f"  Accuracy: {method2_results['accuracy']:.3f}")
        print(f"  Macro F1: {method2_results['macro_f1']:.3f}")
    
    # Compare to baselines
    mlsys_file = Path(f'{output_base}_MLSYS_EVAL') / 'mlsys_evaluation.json'
    if mlsys_file.exists():
        with open(mlsys_file) as f:
            mlsys = json.load(f)
        
        print(f"\nBaselines:")
        if 'xgboost_baseline' in mlsys:
            print(f"  XGBoost: Acc={mlsys['xgboost_baseline']['accuracy']:.3f}, "
                  f"PR-AUC={mlsys['xgboost_baseline']['macro_pr_auc']:.3f}")
        if 'logistic_baseline' in mlsys:
            print(f"  Logistic: Acc={mlsys['logistic_baseline']['accuracy']:.3f}, "
                  f"PR-AUC={mlsys['logistic_baseline']['macro_pr_auc']:.3f}")
    
    # Save summary
    summary = {
        'dataset': 'imagenette',
        'cnn_accuracy': data['metadata']['cnn_acc'],
        'time_minutes': total_time / 60,
        'method1': method1_results,
        'method2': method2_results
    }
    
    with open('results/IMAGENETTE_SUMMARY.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary saved to: results/IMAGENETTE_SUMMARY.json")
    
    return summary


if __name__ == '__main__':
    run_imagenette()
