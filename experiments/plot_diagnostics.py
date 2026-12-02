"""Export Figure 3 from saved development summaries without grid lines."""
import csv
import hashlib
import json
from pathlib import Path
import argparse
import sys
import core as C

ROOT = Path(__file__).resolve().parents[1]


def rows(results, name):
    """Read an explicit saved development summary; no outcome labels are read."""
    path = results / 'development' / (name+'.csv')
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def render(results, output):
    """Recreate both panels with the original data and 600-dpi/vector exports."""
    results, output = Path(results).resolve(), Path(output).resolve()
    if output == ROOT or any(output == ROOT/n or ROOT/n in output.parents for n in ('src','experiments','tests','protocols','results','provenance','course_starter')):
        raise ValueError('Output cannot overwrite packaged sources')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty output directory')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman','DejaVu Serif'], 'font.size': 11,
                         'mathtext.fontset': 'stix', 'axes.grid': False,
                         'axes.unicode_minus': True, 'pdf.fonttype': 42,
                         'svg.fonttype': 'none', 'axes.linewidth': 1,
                         'axes.edgecolor': '#303030', 'xtick.labelsize': 10,
                         'ytick.labelsize': 10})
    strength, calibration, repeated = (rows(results,n) for n in ('strength_grid','calibration','repeated_ranking'))
    fig, axes = plt.subplots(1,2,figsize=(10.8,4.0))
    fig.subplots_adjust(left=.072,right=.99,bottom=.23,top=.89,wspace=.30)
    colors = ['#1f4e79','#548235','#c55a11','#7f7f7f']
    labels = [('adjacent','Adjacent'),('global_cv2',r'Global CV$^2$'),
              ('excess','Excess'),('sparse_global','Sparse-global')]
    for (mechanism,label),color in zip(labels,colors):
        data = sorted((r for r in strength if r['mechanism']==mechanism and float(r['target'])>0),
                      key=lambda r:float(r['target']))
        axes[0].plot([100*float(r['target']) for r in data],
                     [float(r['coefficient']) for r in data], 'o-',color=color,
                     markersize=5.2,linewidth=1.8,label=label)
    axes[0].set(yscale='log',xlabel='Mean fractional score discount (%)',
                ylabel=r'Coefficient $\lambda$ (log scale)',xlim=(.16,2.08))
    axes[0].set_xticks([.25,.5,.75,1,1.25,1.5,1.75,2])
    axes[0].xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    axes[0].legend(loc='upper left',frameon=False,fontsize=9,handlelength=1.6,
                   labelspacing=.28,handletextpad=.45,borderaxespad=.5)
    matched = next(r for r in calibration if r['scope']=='full' and r['method']=='adjacent_matched')
    x=100*float(matched['target'])
    axes[0].axvline(x,color='#333333',linestyle=':',linewidth=.9,zorder=0)
    axes[0].text(x+.015,.028,'matched\n0.52%',fontsize=9,va='bottom')
    indexed={(int(r['split']),r['method']):float(r['spearman_rho']) for r in repeated}
    splits=sorted({s for s,_ in indexed})
    assert len(splits)==30
    names=['excess_fixed','excess_tuned','adjacent_tuned','global_cv2_tuned']
    deltas=[[indexed[s,name]-indexed[s,'original_nsc'] for s in splits] for name in names]
    counts=[dict(better=sum(v>0 for v in values),same=sum(v==0 for v in values),
                 worse=sum(v<0 for v in values)) for values in deltas]
    assert counts[0]==dict(better=9,same=19,worse=2)
    assert counts[1]==dict(better=5,same=22,worse=3)
    bp=axes[1].boxplot(deltas,patch_artist=True,widths=.55,showfliers=False,
                      medianprops=dict(color='#c55a11',linewidth=1.5),
                      whiskerprops=dict(color='#444444',linewidth=1.2),
                      capprops=dict(color='#444444',linewidth=1.2))
    for box,color in zip(bp['boxes'],['#f4b183','#f4b183','#9dc3e6','#a9d18e']):
        box.set(facecolor=color,edgecolor='#444444',linewidth=1.2)
    for i,values in enumerate(deltas,1):
        axes[1].scatter([i]*len(values),values,s=12,color='#444444',alpha=.40,zorder=3)
    axes[1].axhline(0,color='#333333',linewidth=.9,zorder=0)
    axes[1].set_xticks(range(1,5),['Excess fixed\n'+r'$\lambda$=0.5','Excess\ntrain-selected',
                                  'Adjacent\ntrain-selected','Global\ntrain-selected'],fontsize=9)
    axes[1].set(ylim=(-.0125,.0044),ylabel=r'Paired $\Delta\rho$ vs original NSC')
    axes[1].set_yticks([-.012,-.010,-.008,-.006,-.004,-.002,0,.002,.004])
    for ax,title in zip(axes,['(a) Effective strength calibration','(b) Repeated development splits']):
        ax.grid(False,which='both',axis='both')
        ax.set_title(title,fontsize=12,fontweight='bold',pad=8)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in axes:
        assert not any(line.get_visible() for line in ax.get_xgridlines()+ax.get_ygridlines())
        xt=[label for value,label in zip(ax.get_xticks(),ax.get_xticklabels()) if ax.get_xlim()[0]<=value<=ax.get_xlim()[1]]
        yt=[label for value,label in zip(ax.get_yticks(),ax.get_yticklabels()) if ax.get_ylim()[0]<=value<=ax.get_ylim()[1]]
        for label in [ax.xaxis.label,ax.yaxis.label,ax.title,*xt,*yt]:
            box=label.get_window_extent(renderer)
            assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height, (label.get_text(),box.bounds,fig.bbox.bounds)
    output.mkdir(parents=True,exist_ok=True)
    for extension in ['png','pdf','svg']:
        fig.savefig(output/('Figure3_no_grid_600dpi.'+extension),dpi=600,facecolor='white')
    plt.close(fig)
    metadata=dict(grid=False,dpi=600,pixels=[6480,2400],original_final_label_accesses=0,
                  split_counts=dict(zip(names,counts)),
                  data_sha256={n:hashlib.sha256((results/'development'/(n+'.csv')).read_bytes()).hexdigest()
                               for n in ['strength_grid','calibration','repeated_ranking']})
    (output/'figure_provenance.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('PASS: no grid; 6480 x 2400 PNG at 600 dpi; PDF and SVG exported')


def main():
    """Export Figure 3 from packaged references or a regenerated result folder."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    render(args.results,args.output)


if __name__=='__main__':
    main()
