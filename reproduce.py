"""Reproduce development and replay frozen final results without original final labels."""
import argparse
import ast
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"experiments"))
import core as C
import result_io as I
import report_tables as R

def output_directory(path):
    """Reject destinations that could overwrite packaged sources or references."""
    path=Path(path).resolve()
    if path==ROOT:
        raise ValueError("Output cannot replace the repository")
    for name in ("course_starter","src","experiments","tests","protocols","results","provenance"):
        protected=ROOT/name
        if path==protected or protected in path.parents:
            raise ValueError("Output must be outside sources and reference results")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("Use a new empty output directory")
    path.mkdir(parents=True,exist_ok=True)
    return path

def check_layout():
    """Validate the self-contained package, fixed primary interface and concise docs."""
    if sys.version_info<(3,9):
        raise RuntimeError("Python 3.9 or later is required")
    checked=I.verify_package()
    assert not list(ROOT.rglob("final_labels.json"))
    own_sources=[ROOT/"reproduce.py",ROOT/"student_score.py"]
    for name in ("src","experiments","tests"):
        own_sources+=list((ROOT/name).glob("*.py"))
    for path in own_sources:
        tree=ast.parse(path.read_text(encoding="utf-8"))
        assert ast.get_docstring(tree),path
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                assert ast.get_docstring(node),(path,getattr(node,"name",""))
    student=C.module("packaged_primary_layout",ROOT/"student_score.py")
    assert student.SELECTED_LAMBDA==.5
    return checked

def step(name,relative,arguments,output,steps):
    """Run one isolated entry point and save its log and return code."""
    command=[sys.executable,"-B",str(ROOT/relative)]+[str(value) for value in arguments]
    env=dict(os.environ,PYTHONIOENCODING="utf-8",PYTHONDONTWRITEBYTECODE="1")
    started=time.perf_counter()
    result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace")
    (output/(name+".log")).write_text(result.stdout+result.stderr,encoding="utf-8")
    steps.append(dict(name=name,returncode=result.returncode,elapsed_seconds=time.perf_counter()-started))
    print(("PASS" if result.returncode==0 else "FAIL")+": "+name,flush=True)
    if result.returncode:
        raise RuntimeError("Inspect "+str(output/(name+".log")))

def export_summary(output):
    """Collect regenerated split metrics without refitting any final-set parameter."""
    ranking=[];budgets=[]
    for split,folder,ranking_name in (("development",output/"development","full_ranking.csv"),("final",output/"final","ranking.csv")):
        if not folder.exists():
            continue
        for row in I.csv_rows(folder/ranking_name):
            ranking.append(dict(split=split,method=row["method"],spearman_rho=row["spearman_rho"],
                tau_b=row["tau_b"],controlled_tau_b=row["controlled_tau_b"],score_ties=row["score_ties"],
                corrected=row["corrected"],damaged=row["damaged"],net_corrections=row["net_corrections"]))
        budget_name="full_budget_selection.csv" if split=="development" else "budget_selection.csv"
        for row in I.csv_rows(folder/budget_name):
            budgets.append(dict(split=split,**{key:row[key] for key in (
                "parameter_cap","k","eligible","oracle_ppl","method","status","mean_best_ppl","mean_regret","sd_best_ppl","trials")}))
    summary=output/"summary"
    summary.mkdir()
    C.write_csv(summary/"ranking.csv",ranking)
    C.write_csv(summary/"budget_selection.csv",budgets)
    lines=["# Reproduced main-study results","","Primary: excess-adjacency NSC, lambda=0.5.",
        "Development improvements are small and do not extend to the frozen final panel.","",
        "| Split | Method | Spearman rho | Tau-b | Controlled tau-b |",
        "|---|---|---:|---:|---:|"]
    for row in ranking:
        if row["method"] in ("original_nsc","adjacent_fixed","excess_fixed","global_fixed","position_example"):
            lines.append("| "+row["split"]+" | "+row["method"]+" | "+
                " | ".join(f"{float(row[key]):.6f}" for key in ("spearman_rho","tau_b","controlled_tau_b"))+" |")
    (summary/"tables.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return dict(ranking_rows=len(ranking),budget_rows=len(budgets))

def main():
    """Run the selected reproducibility stage and always write an audit record.
    
    all runs controlled checks, development regeneration and frozen-result
    replay. Individual stages use the same fixed inputs. Output must be a
    new directory outside packaged code and references; failures retain logs.
    The original final-label source is blocked throughout.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("all","check","development","final","plots"),default="all")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    parser.add_argument("--with-plots",action="store_true",help="Include report figures with --stage all")
    args=parser.parse_args()
    if args.with_plots and args.stage!="all":
        parser.error("Use --with-plots with --stage all, or --stage plots alone")
    output=output_directory(args.output)
    started=time.perf_counter()
    steps=[]
    record=dict(stage=args.stage,steps=steps,primary_method="excess_fixed",coefficient=.5,
        original_final_label_opens=0,python=sys.version)
    try:
        record["packaged_files_verified"]=check_layout()
        if args.stage in ("all","check"):
            for name,file in (("adjacent_tests","tests/test_adjacent.py"),("excess_tests","tests/test_excess.py"),
                ("evaluation_tests","tests/test_evaluation.py"),("source_integrity_tests","tests/test_source_integrity.py"),("starter_checks","experiments/check_starter_safe.py")):
                step(name,file,[],output,steps)
        if args.stage in ("all","development"):
            step("development","experiments/development.py",["--output",output/"development"],output,steps)
        if args.stage in ("all","final"):
            step("saved_final","experiments/verify_final.py",["--output",output/"final"],output,steps)
        if args.stage not in ("check","plots"):
            record["summary"]=export_summary(output)
            if args.stage=="all":
                record["report_tables"]=R.export(output)
        if args.with_plots or args.stage=="plots":
            inputs=output if args.with_plots else ROOT/"results"
            step("report_figures","experiments/plot_results.py",["--results",inputs,"--output",output/"figures"],output,steps)
            record["figures"]=C.read_json(output/"figures/figure_provenance.json")
            step("diagnostics_figure","experiments/plot_diagnostics.py",["--results",inputs,"--output",output/"figures/diagnostics"],output,steps)
            record["diagnostics"]=C.read_json(output/"figures/diagnostics/figure_provenance.json")
        record["status"]="passed"
    except Exception as error:
        record.update(status="failed",error=str(error))
        raise
    finally:
        record["elapsed_seconds"]=time.perf_counter()-started
        C.write_json(output/"validation.json",record)
    print(f"PASS: final-code {args.stage}; {record['elapsed_seconds']:.2f} seconds",flush=True)
    print(output,flush=True)

if __name__=="__main__":
    main()
