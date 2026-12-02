"""Replay the frozen final evaluation from saved predictions and recorded outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile
import core as C
import fixed_scores as F
import result_io as I
from source_integrity import executable_ast

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"results/final"

def frozen_evidence():
    """Validate historical source hashes and freeze-before-outcome chronology.
    
    Checks archive members as data, without extraction or execution. The
    packaged scorer must preserve the frozen executable AST; documentation
    may be expanded. Also checks untouched course files and frozen constants.
    Returns the historical manifest and completed one-access journal.
    """
    receipt=C.read_json(ROOT/"provenance/freeze_receipt.json")
    journal=C.read_json(ROOT/"provenance/final_access_journal.json")
    # Inspect archive bytes only; do not execute its historical final evaluator.
    with zipfile.ZipFile(ROOT/"provenance/frozen_before_final.zip") as archive:
        names=archive.namelist()
        assert not any(Path(name).name.lower()=="final_labels.json" for name in names)
        manifest_bytes=archive.read("freeze_manifest.json")
        assert hashlib.sha256(manifest_bytes).hexdigest()==receipt["manifest_sha256"]
        manifest=json.loads(manifest_bytes)
        for name,expected in manifest["hashes"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==expected,name
        for name in ("course_starter/nsc.py","course_starter/evaluate.py"):
            assert archive.read(name)==(ROOT/name).read_bytes(),name
        for name in ("architectures.json","resources.json","splits.json","development_labels.json","provenance.json"):
            assert archive.read("course_starter/data/"+name)==(ROOT/"course_starter/data"/name).read_bytes()
        original=executable_ast(archive.read("src/excess_score.py").decode("utf-8"))
        packaged=executable_ast((ROOT/"src/excess_score.py").read_text(encoding="utf-8"))
        assert original==packaged
        assert archive.read("protocol.json")==(ROOT/"protocols/final.json").read_bytes()
    assert journal["status"]=="completed" and journal["final_label_open_count"]==1
    assert C.digest(REFERENCE/"validation.json")==journal["validation_sha256"]
    assert C.digest(REFERENCE/"predictions_before_labels.csv")==journal["predictions_sha256"]
    assert manifest["frozen_at_utc"]<journal["predictions_locked_at"]<journal["started_at"]<journal["completed_at"]
    return manifest,journal

def final_panel(predictions,outcomes):
    """Align saved records with the prescribed final IDs without original label access."""
    configs=C.read_json(C.STARTER/"data/architectures.json")
    resources=C.read_json(C.STARTER/"data/resources.json")
    splits=C.read_json(C.STARTER/"data/splits.json")
    assert len(predictions)==len(outcomes)==100
    assert [row["architecture_id"] for row in predictions]==splits["final"]
    assert set(outcomes)==set(splits["final"])
    panel=[]
    for row in predictions:
        key=row["architecture_id"]
        ppl=outcomes[key]
        assert C.math.isfinite(ppl) and ppl>0
        assert int(row["d_model"])==configs[key]["d_model"]
        assert float(row["parameters"])==resources[key]["total"]
        panel.append(dict(id=key,width=int(row["d_model"]),parameters=float(row["parameters"]),
            original=float(row["original_nsc"]),ppl=ppl,quality=-ppl))
    return panel,configs

def run(output):
    """Replay fixed final metrics using saved predictions and recorded outcomes.
    
    No original final-label path or fitting operation is accepted. Rebuilds
    all 1,200 architecture scores with frozen constants, verifies 12 ranking
    and 104 selection rows, and writes a new audit plus the one harmful
    primary pair reversal. output must be new or empty.
    """
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty output directory")
    output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    I.verify_package()
    manifest,journal=frozen_evidence()
    predictions=I.csv_rows(REFERENCE/"predictions_before_labels.csv")
    outcomes={row["architecture_id"]:float(row["perplexity"]) for row in I.csv_rows(REFERENCE/"recorded_outcomes.csv")}
    panel,configs=final_panel(predictions,outcomes)
    protocol=C.read_json(ROOT/"protocols/final.json")
    assert protocol["coefficients"]["primary_excess"]==.5
    methods={name:[float(row[name]) for row in predictions] for name in protocol["methods"]}
    interfaces=C.module("final_package_student",ROOT/"student_score.py")
    for i,row in enumerate(panel):
        regenerated=F.all_scores(configs[row["id"]],row["parameters"],protocol)
        for name in protocol["methods"]:
            assert regenerated[name]==methods[name][i],(row["id"],name)
        assert C.EV.canonical(interfaces.score(configs[row["id"]]))==methods["excess_fixed"][i]
    indices=list(range(100))
    ranking=[dict(method=name,**C.ranking(panel,values,indices)) for name,values in methods.items()]
    C.write_csv(output/"ranking.csv",ranking)
    I.equivalent(I.csv_rows(REFERENCE/"ranking.csv"),I.csv_rows(output/"ranking.csv"),"final ranking")
    ppl=[row["ppl"] for row in panel]
    budget_rows=I.csv_rows(REFERENCE/"budget_selection.csv")
    regenerated=[]
    baseline_cache={}
    for row in budget_rows:
        actual=dict(row)
        budget,k=int(row["parameter_cap"]),int(row["k"])
        pool=[i for i,r in enumerate(panel) if r["parameters"]<=budget]
        assert len(pool)==int(row["eligible"])
        if row["status"]!="evaluated":
            assert len(pool)<k
        else:
            values=None if row["method"]=="random" else methods[row["method"]]
            seed=202627+budget+k
            stats,sets=C.selection_trials(pool,values,k,ppl,seed,protocol["trials"])
            if (budget,k) not in baseline_cache:
                baseline_cache[budget,k]=C.selection_trials(pool,methods["original_nsc"],k,ppl,seed,protocol["trials"])
            baseline,base_sets=baseline_cache[budget,k]
            stats.update(regret_improvement_vs_nsc=baseline["mean_regret"]-stats["mean_regret"],
                selection_change_fraction=C.statistics.mean(a!=b for a,b in zip(base_sets,sets)))
            assert C.math.isclose(float(row["oracle_ppl"]),min(ppl[i] for i in pool),abs_tol=1e-12)
            for field,value in stats.items():
                assert C.math.isclose(float(row[field]),value,rel_tol=1e-10,abs_tol=1e-12)
                actual[field]=value
        regenerated.append(actual)
    C.write_csv(output/"budget_selection.csv",regenerated)
    I.equivalent(budget_rows,I.csv_rows(output/"budget_selection.csv"),"final budget")
    changes=[]
    quality=[row["quality"] for row in panel]
    for i,j in C.all_pairs(indices):
        effect=C.transitions(methods["original_nsc"],methods["excess_fixed"],quality,[(i,j)])
        if effect["changed_pairs"]:
            changes.append(dict(id_a=panel[i]["id"],id_b=panel[j]["id"],
                parameters_a=panel[i]["parameters"],parameters_b=panel[j]["parameters"],
                d_model_a=panel[i]["width"],d_model_b=panel[j]["width"],
                ppl_a=panel[i]["ppl"],ppl_b=panel[j]["ppl"],
                nsc_a=methods["original_nsc"][i],nsc_b=methods["original_nsc"][j],
                excess_a=methods["excess_fixed"][i],excess_b=methods["excess_fixed"][j],
                corrected=effect["corrected"],damaged=effect["damaged"],
                size_controlled=bool(C.controlled(panel,[(i,j)]))))
    C.write_json(output/"primary_changed_pairs.json",changes)
    assert len(changes)==1 and changes[0]["corrected"]==0 and changes[0]["damaged"]==1
    summary=dict(status="passed",mode="saved frozen-result replay; no new final evaluation",
        frozen_source_files_verified=len(manifest["hashes"]),ranking_rows_verified=len(ranking),
        budget_rows_verified=len(budget_rows),all_frozen_architecture_scores_reproduced=True,
        original_final_label_opens=0,historical_final_label_opens=journal["final_label_open_count"],
        freeze_before_predictions_before_outcomes=True,primary_coefficient=.5,
        elapsed_seconds=time.perf_counter()-started)
    C.write_json(output/"validation.json",summary)
    print("PASS: saved final replay; 12 ranking rows and 104 budget rows",flush=True)
    return summary

def main():
    """Verify saved final records without offering an original-label input option."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.output)

if __name__=="__main__":
    main()
