"""Reproduce the fixed development study with training-only coefficient selection."""
import argparse
from collections import Counter
from pathlib import Path
import platform
import sys
import time
import core as C
import development_helpers as D
import result_io as I

ROOT=Path(__file__).resolve().parents[1]

def run(output):
    """Regenerate the historical development analyses into a new empty directory.
    
    The fixed protocol determines grids, targets, seeds and resource budgets.
    Only development labels enter training-side coefficient selection.
    Returns a validation record after comparison with all 14 compact
    references; detailed per-pair and selected-set exports are also generated.
    """
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty output directory")
    output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    I.verify_package()
    protocol=C.read_json(ROOT/"protocols/development.json")
    panel=C.load_panel()
    indices=list(range(len(panel)))
    grid_scores={m:{a:C.score_values(panel,C.penalties(panel,m),a) for a in protocol["grid"]}
                 for m in ("adjacent","global_cv2","excess")}
    methods,fits,threshold=D.fit_methods(panel,indices,grid_scores)
    assert next(r["coefficient"] for r in fits if r["method"]=="excess_tuned")==.5
    ranking=[dict(method=name,**C.ranking(panel,values,indices)) for name,values in methods.items()]
    calibration=D.calibration_rows(panel,indices,indices,fits,"full")
    strength_rows=[]
    for target in protocol["matched_strength"]["targets"]:
        for mechanism in D.MECHANISMS:
            values=C.penalties(panel,mechanism,threshold)
            coefficient=C.calibrate(values,target)
            strength_rows.append(dict(target=target,mechanism=mechanism,status="evaluated",
                coefficient=coefficient,actual_mean_discount=C.mean_discount(values,coefficient),
                positive_penalties=sum(v>0 for v in values),threshold=threshold if mechanism=="sparse_global" else 0.0,
                **C.ranking(panel,C.score_values(panel,values,coefficient),indices)))
    budgets,traces=D.budget_rows(panel,methods,indices,"full",protocol["evaluation"])
    repeated,repeat_budgets,assignments,split_rows,tuning=[],[],[],[],[]
    for number,seed in enumerate(protocol["repeated_splits"]["seeds"]):
        train,test=C.split_indices(panel,seed,protocol["repeated_splits"]["test_fraction"])
        assert not set(train)&set(test) and set(train)|set(test)==set(indices)
        fitted,local_fits,_=D.fit_methods(panel,train,grid_scores)
        assignments.append((train,test))
        split_rows.append(dict(split=number,seed=seed,train_ids=[panel[i]["id"] for i in train],
            test_ids=[panel[i]["id"] for i in test]))
        calibration+=D.calibration_rows(panel,train,test,local_fits,str(number))
        for mechanism,grid in grid_scores.items():
            for coefficient,values in grid.items():
                tuning.append(dict(split=number,mechanism=mechanism,coefficient=coefficient,
                    train_spearman=C.EV.correlation(C.EV.ranks([values[i] for i in train]),
                        C.EV.ranks([panel[i]["quality"] for i in train]))))
        repeated += [dict(split=number,seed=seed,method=name,**C.ranking(panel,values,test))
                     for name,values in fitted.items()]
        rows,sets=D.budget_rows(panel,fitted,test,str(number),protocol["evaluation"])
        repeat_budgets+=rows
        traces+=sets
        if (number+1)%10==0:
            print(f"PASS: development subsets {number+1}/30",flush=True)
    coverage,coverage_summary=D.coverage_rows(panel,assignments,methods)
    tables={
        "full_ranking.csv":ranking,"matched_pairwise_stability.csv":D.matched_comparisons(repeated),
        "paired_budget_comparisons.csv":D.budget_comparisons(repeat_budgets),
        "strength_grid.csv":strength_rows,"calibration.csv":calibration,"repeated_ranking.csv":repeated,
        "train_lambda_grid.csv":tuning,"full_budget_selection.csv":budgets,
        "repeated_budget_selection.csv":repeat_budgets,"repeated_budget_summary.csv":D.budget_summary(repeat_budgets),
        "selected_sets.csv":traces,"pair_coverage.csv":coverage}
    for name,rows in tables.items():
        C.write_csv(output/name,rows)
    C.write_json(output/"split_assignments.json",split_rows)
    C.write_json(output/"stability_summary.json",D.summarize_splits(repeated))
    C.write_json(output/"coverage_summary.json",coverage_summary)
    C.write_json(output/"protocol.json",protocol)
    grid_rows=[dict(mechanism=kind,coefficient=a,**C.ranking(panel,values,indices))
        for kind,grid in grid_scores.items() for a,values in grid.items()]
    C.write_csv(output/"lambda_grid.csv",grid_rows)
    score_rows=[dict(architecture_id=row["id"],d_model=row["width"],parameters=row["parameters"],valid_ppl=row["ppl"],
        **{name:values[i] for name,values in methods.items()}) for i,row in enumerate(panel)]
    C.write_csv(output/"architecture_scores.csv",score_rows)
    checked=I.compare_development(output)
    validation=dict(status="passed",development_architectures=len(panel),repeated_splits=len(assignments),
        reference_comparisons=checked,original_final_label_opens=0,primary_method="excess_fixed",
        coefficient=.5,elapsed_seconds=time.perf_counter()-started,python=platform.python_version(),
        interpretation="Overlapping, previously inspected development subsets; descriptive stability only")
    C.write_json(output/"validation.json",validation)
    print(f"PASS: development; {len(checked)} reference comparisons",flush=True)
    return validation

def main():
    """Run from any working directory using an explicit result destination."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.output)

if __name__=="__main__":
    main()
