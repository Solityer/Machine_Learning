"""
model_selection.py
==================
OOB-error-based hyperparameter search for the Random Forest.

Search strategy
---------------
We iterate over a predefined parameter grid and train one RandomForest per
combination.  The OOB error (1 - OOB_accuracy) is used as the selection
criterion because:
  1. It is estimated "for free" during training without a separate validation set.
  2. OOB samples are drawn from the same distribution as training data.
  3. Each training sample is evaluated by trees that did NOT see it during
     bootstrap training, providing an unbiased estimate.

Reduced grid vs. full grid
--------------------------
The full grid specified in the experiment (3×4×3×3×2 = 216 combos) would
require >200 forests to train.  With a self-implemented forest, this is
impractical.  We use a reduced grid (see SEARCH_PARAM_GRID) that still
covers key hyperparameter ranges.  Reason documented in README.

The final model is retrained with the best parameters and a larger
n_estimators on the full training set.
"""

import time
import pathlib
import json
import csv
import numpy as np
from typing import Optional, List, Dict, Any, Tuple

from .random_forest import RandomForestClassifierFromScratch


# ---------------------------------------------------------------------------
# Parameter grid (reduced for practical speed with self-implemented forest)
# ---------------------------------------------------------------------------

SEARCH_PARAM_GRID: Dict[str, List[Any]] = {
    "n_estimators":        [10, 20],       # small for search speed
    "max_depth":           [4, 8, 12],
    "min_samples_split":   [2, 5],
    "min_samples_leaf":    [1, 2],
    "max_features":        ["sqrt", "log2"],
}
# Total: 2 × 3 × 2 × 2 × 2 = 48 combinations


def _build_grid(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """Expand a parameter grid dict into a list of individual param dicts."""
    keys = list(param_grid.keys())
    values = list(param_grid.values())

    def recurse(idx: int, current: Dict) -> List[Dict]:
        if idx == len(keys):
            return [dict(current)]
        results = []
        for v in values[idx]:
            current[keys[idx]] = v
            results.extend(recurse(idx + 1, current))
        return results

    return recurse(0, {})


def _model_complexity(params: Dict[str, Any]) -> Tuple:
    """
    Tie-breaking key: prefer simpler models (smaller depth, fewer trees).
    Returns a tuple suitable for min() comparison.
    """
    md = params["max_depth"] if params["max_depth"] is not None else 9999
    return (md, params["n_estimators"], params["min_samples_split"])


# ---------------------------------------------------------------------------
# Main search function
# ---------------------------------------------------------------------------

def oob_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    class_weight: str = "balanced",
    random_state: int = 42,
    results_dir: Optional[str] = None,
    max_search_samples: Optional[int] = None,
) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]]]:
    """
    Exhaustive OOB-error search over param_grid.

    Parameters
    ----------
    X_train, y_train : training data (may be a subsample for speed)
    param_grid       : dict of param → list of values to try
    class_weight     : passed to RandomForest
    random_state     : master seed
    results_dir      : if given, save CSV/JSON results here
    max_search_samples : if given, subsample training data for search speed

    Returns
    -------
    best_params   : Dict  – parameter combination with lowest OOB error
    best_oob_err  : float – corresponding OOB error
    all_results   : List[Dict] – results for every combination
    """
    if param_grid is None:
        param_grid = SEARCH_PARAM_GRID

    grid = _build_grid(param_grid)
    n_combos = len(grid)

    print(f"\n{'='*70}")
    print(f"[OOB SEARCH] Parameter combinations: {n_combos}")
    print(f"[OOB SEARCH] Training samples available: {len(y_train)}")

    # Optional subsampling for speed
    X_s, y_s = X_train, y_train
    if max_search_samples is not None and len(y_train) > max_search_samples:
        from .data_utils import stratified_sample
        X_s, y_s = stratified_sample(X_train, y_train, max_search_samples, random_state)
        print(f"[OOB SEARCH] Subsampled to {len(y_s)} samples for search speed")
    print('='*70)

    all_results: List[Dict[str, Any]] = []
    rng = np.random.RandomState(random_state)

    for combo_idx, params in enumerate(grid):
        combo_seed = int(rng.randint(0, 2**31 - 1))
        print(f"\n[Combo {combo_idx+1:>3d}/{n_combos}] {params}")
        t0 = time.time()

        rf = RandomForestClassifierFromScratch(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            min_impurity_decrease=0.0,
            max_features=params["max_features"],
            class_weight=class_weight,
            random_state=combo_seed,
        )
        rf.fit(X_s, y_s)

        oob_err = rf.oob_error_ if rf.oob_error_ is not None else float("nan")
        elapsed = time.time() - t0

        result_row = {**params, "oob_error": oob_err, "elapsed_sec": round(elapsed, 2)}
        all_results.append(result_row)
        print(f"  → OOB error = {oob_err:.6f}  ({elapsed:.1f}s)")

    # ---- Select best parameter combination ----
    valid_results = [r for r in all_results if not np.isnan(r["oob_error"])]
    if not valid_results:
        raise RuntimeError("All OOB searches returned NaN. Check data/model.")

    best_oob = min(r["oob_error"] for r in valid_results)
    # Among ties: prefer simpler model
    candidates = [r for r in valid_results if r["oob_error"] == best_oob]
    best_row = min(candidates, key=lambda r: _model_complexity(r))

    best_params = {
        k: best_row[k] for k in param_grid
    }
    best_oob_err = best_row["oob_error"]

    print(f"\n{'='*70}")
    print(f"[OOB SEARCH] Best params: {best_params}")
    print(f"[OOB SEARCH] Best OOB error: {best_oob_err:.6f}")
    print('='*70)

    # ---- Save results ----
    if results_dir is not None:
        _save_results(all_results, best_params, best_oob_err, results_dir)

    return best_params, best_oob_err, all_results


# ---------------------------------------------------------------------------
# Result saving
# ---------------------------------------------------------------------------

def _save_results(
    all_results: List[Dict[str, Any]],
    best_params: Dict[str, Any],
    best_oob_err: float,
    results_dir: str,
) -> None:
    """Save OOB search results to CSV and JSON."""
    out = pathlib.Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # CSV – all combinations
    csv_path = out / "oob_search_results.csv"
    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"[OOB SEARCH] Results saved → {csv_path}")

    # JSON – best params summary
    summary = {"best_params": best_params, "best_oob_error": best_oob_err}
    json_path = out / "oob_best_params.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OOB SEARCH] Best params saved → {json_path}")

    # JSON – full search results + summary
    full_json_path = out / "oob_search_results.json"
    with open(full_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_params": best_params,
                "best_oob_error": best_oob_err,
                "all_results": all_results,
            },
            f,
            indent=2,
        )
    print(f"[OOB SEARCH] Full results saved → {full_json_path}")
