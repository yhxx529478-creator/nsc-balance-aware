"""Recreate report figures from saved metric tables, without training or fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import core as C

ROOT=Path(__file__).resolve().parents[1]
METHODS=(("adjacent_fixed","Adjacent penalty\n(lambda=0.1)"),
         ("excess_fixed","Excess penalty\n(lambda=0.5)"))

def load_rankings(path):
    """Read one metric table and require a unique row for each plotted method.

path is full_ranking.csv or ranking.csv. Returns a method-indexed mapping.
Only aggregate metrics are read; no original outcome labels are loaded.
    """
    with Path(path).open(encoding="utf-8-sig",newline="") as handle:
        rows=list(csv.DictReader(handle))
    result={row["method"]:row for row in rows}
    if len(result)!=len(rows):
        raise ValueError("Duplicate method rows")
    for method in ("original_nsc","adjacent_fixed","excess_fixed"):
        if method not in result:
            raise ValueError("Missing plotted method: "+method)
    return result

def panel_records(rankings,figure,panel,controlled=False):
    """Return plotted correction/damage counts and pair totals for one panel."""
    baseline=rankings["original_nsc"]
    prefix="controlled_" if controlled else ""
    pair_key="matched_pairs" if controlled else "pairs"
    records=[]
    for method,_ in METHODS:
        row=rankings[method]
        assert row[pair_key]==baseline[pair_key]
        corrected=int(row[prefix+"corrected"])
        damaged=int(row[prefix+"damaged"])
        assert corrected>=0 and damaged>=0
        records.append(dict(figure=figure,panel=panel,method=method,
            pairs=int(row[pair_key]),corrected=corrected,damaged=damaged))
    return records

def draw(records,panels,title,output,stem):
    """Draw a two-panel correction/error chart and export PNG, PDF and SVG.

records contains counts from panel_records; panels supplies panel titles.
Both panels share one vertical scale. PNG uses 600 dpi; PDF and SVG are
vector exports. No figure is presented as an independent statistical test.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":10,
        "axes.grid":False,"axes.titlesize":10,"axes.labelsize":10,"xtick.labelsize":9,
        "pdf.fonttype":42,"svg.fonttype":"none","axes.unicode_minus":False})
    fig,axes=plt.subplots(1,2,figsize=(7,3.6),sharey=True)
    fig.subplots_adjust(left=.09,right=.985,bottom=.25,top=.68,wspace=.2)
    width=.28
    maximum=max(record[field] for record in records for field in ("corrected","damaged"))
    for ax,(panel,heading) in zip(axes,panels):
        rows=[next(record for record in records if record["panel"]==panel and record["method"]==method)
            for method,_ in METHODS]
        for offset,field,color,hatch,label in (
            (-width/2,"corrected","#24775C","","Corrected pairs"),
            (width/2,"damaged","#CC783C","///","New errors")):
            bars=ax.bar([i+offset for i in range(2)],[r[field] for r in rows],
                width=width,color=color,edgecolor="#333333",linewidth=.5,hatch=hatch,label=label,zorder=3)
            for bar in bars:
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.08,
                    str(int(bar.get_height())),ha="center",va="bottom",fontsize=10)
        ax.set_title(heading,pad=23,fontweight="bold")
        ax.text(.5,1.035,f'n = {rows[0]["pairs"]:,} architecture pairs',
            transform=ax.transAxes,ha="center",va="bottom",fontsize=9,color="#444444")
        ax.set_xticks([0,1],[label for _,label in METHODS])
        ax.set_xlim(-.55,1.55)
        ax.set_ylim(0,maximum+.8)
        ax.set_yticks(range(maximum+1))
        ax.grid(False,which="both",axis="both")
        ax.set_axisbelow(True)
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="both",length=0,pad=6)
    axes[0].set_ylabel("Number of architecture pairs")
    fig.suptitle(title,y=.99,fontsize=11,fontweight="bold")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.53,.93),ncol=2,frameon=False)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    legend_box=fig.legends[0].get_window_extent(renderer)
    for ax in axes:
        assert not legend_box.overlaps(ax.title.get_window_extent(renderer)), "Legend overlaps panel title"
        assert not any(line.get_visible() for line in ax.get_xgridlines()+ax.get_ygridlines()), "Grid must be disabled"
        labels=[label.get_window_extent(renderer) for label in ax.get_xticklabels()]
        assert not labels[0].overlaps(labels[1]), "Method labels overlap"
        assert all(box.x0>=0 and box.x1<=fig.bbox.width and box.y0>=0 for box in labels), "Clipped method label"
    for extension in ("png","pdf","svg"):
        fig.savefig(output/(stem+"."+extension),dpi=600,facecolor="white")
    plt.close(fig)

def render(results,output):
    """Generate two figures, captions, plotted data and source-checksum metadata.

results must contain development/full_ranking.csv and final/ranking.csv,
either packaged references or one complete regenerated run. output must
be new or empty and must not replace package sources or reference data.
Returns metadata with filenames, runtime and the exact plotted counts.
    """
    started=time.perf_counter()
    results=Path(results).resolve()
    output=Path(output).resolve()
    for name in ("src","experiments","tests","course_starter","protocols","results","provenance"):
        protected=ROOT/name
        if output==protected or protected in output.parents:
            raise ValueError("Figure output cannot overwrite packaged inputs")
    if output==ROOT or (output.exists() and any(output.iterdir())):
        raise ValueError("Use a new empty figure output directory")
    output.mkdir(parents=True,exist_ok=True)
    try:
        import matplotlib
    except ImportError as error:
        raise RuntimeError("Install plotting dependencies: python -m pip install -r requirements-plots.txt") from error
    paths={"development":results/"development/full_ranking.csv","final":results/"final/ranking.csv"}
    dev,final=(load_rankings(paths[name]) for name in ("development","final"))
    records=panel_records(dev,"pairwise_ranking_changes","all")
    records+=panel_records(dev,"pairwise_ranking_changes","size_controlled",True)
    draw(records,(("all","(a) All development pairs"),("size_controlled","(b) Size-controlled pairs")),
        "Development pairwise ranking changes",output,"pairwise_ranking_changes")
    comparison=panel_records(dev,"development_final_changes","development")
    comparison+=panel_records(final,"development_final_changes","final")
    draw(comparison,(("development","(a) Development"),("final","(b) Frozen final")),
        "Development and frozen final results",output,"development_final_changes")
    records+=comparison
    with (output/"plotted_data.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    captions={
        "pairwise_ranking_changes":"Pairwise corrections and new errors relative to original NSC on the 100 development architectures. Panels show all 4,950 pairs and 180 same-width pairs with min/max parameter ratio at least 0.90. The adjacent penalty corrects 3 and harms 3 overall; the excess penalty corrects 4 and harms 1. Under size control the respective counts are 0/1 and 1/1. These are exploratory development results.",
        "development_final_changes":"Pairwise corrections and new errors relative to original NSC. The development counts are adjacent 3/3 and excess 4/1; the frozen final counts are adjacent 1/4 and excess 0/1. Each split has 100 architectures and 4,950 pairs. The small development benefit does not extend to final. Overlapping pairs are not independent trials."}
    for name,caption in captions.items():
        (output/(name+"_caption.txt")).write_text(caption+"\n",encoding="utf-8")
    metadata=dict(status="passed",matplotlib_version=matplotlib.__version__,font="DejaVu Serif",
        source_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()},
        grid=False,plotted_rows=records,figure_count=2,image_files=6,original_final_label_opens=0,
        elapsed_seconds=time.perf_counter()-started)
    (output/"figure_provenance.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print("PASS: report figures; 2 figures exported as PNG (600 dpi), PDF and SVG",flush=True)
    return metadata

def main():
    """Render from saved aggregate tables without rerunning evaluation."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    render(args.results,args.output)

if __name__=="__main__":
    main()
