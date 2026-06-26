"""
Evaluation module for landslide segmentation models.

Loads saved .npz results and computes comprehensive metrics including:
- Pixel Accuracy (PA) and mean PA
- Per-class IoU and mIoU
- Precision, Recall, F1-score
- Cohen's Kappa coefficient (novel)
- Matthews Correlation Coefficient (novel)

Novel additions over the reference (waterybye) implementation:
- Cohen's Kappa: bias-corrected agreement metric
- MCC: balanced metric even with extreme class imbalance
"""

import numpy as np
from metrics import compute_all_metrics


def modeleval(save_test_model, var=None, f=None):
    """
    Evaluate a saved model's predictions and write results.
    
    Args:
        save_test_model: Name stem for the .npz results file.
        var: Optional label for the evaluation split (e.g., 'test', 'val').
        f: Optional file handle to write results to.
    
    Loads predictions from data/results/{save_test_model}.npz and computes
    all metrics using the comprehensive metrics module.
    """
    results = np.load(f'data/results/{save_test_model}.npz')
    inputs, labels, outputs = results['inputs'], results['labels'], results['outputs']
    del results

    # Get predictions from output logits
    predictions = outputs.argmax(axis=1)

    # Compute all metrics using the new comprehensive module
    m = compute_all_metrics(predictions, labels, n_classes=2)

    # Count images where recall >= 0.3 (landslide detection rate)
    n_samples = len(labels)
    r_count = 0
    for label, pred in zip(labels, predictions):
        rec_i = ((pred == 1) & (label == 1)).sum()
        total_pos = (label == 1).sum()
        if total_pos > 0 and (rec_i / total_pos) >= 0.3:
            r_count += 1
    detection_rate = r_count / n_samples if n_samples > 0 else 0.0

    # Format results
    header = f'**********{var}**********' if var else '**********results**********'
    
    result_lines = [
        header,
        f'PA: {m["pixel_accuracy"]:.4f}, mPA: {m["mean_pixel_accuracy"]:.4f}',
        f'mIoU: {m["mean_iou"]:.4f}, background_iou: {m["per_class_iou"][0]:.4f}, '
        f'landslide_iou: {m["per_class_iou"][1]:.4f}',
        f'pre: {m["per_class_precision"][1]:.4f}, rec: {m["per_class_recall"][1]:.4f}, '
        f'f1: {m["per_class_f1"][1]:.4f}',
        f'kappa: {m["kappa"]:.4f}, mcc: {m["mcc"]:.4f}',
        f'detection_rate (rec>=0.3): {detection_rate:.4f}',
    ]

    # Print results
    for line in result_lines:
        print(line)

    # Write to file if provided
    if f is not None:
        for line in result_lines:
            f.write(line + '\n')

    return m