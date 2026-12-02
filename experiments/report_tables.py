"""Export final-report tables from regenerated results and checked run logs."""
import re
from pathlib import Path
import core as C
import result_io as I


def export(run):
    """Export Tables 1-6 without selecting coefficients or reopening final labels."""
    run=Path(run)
    out=run/'summary/report_tables'
    out.mkdir()
    dev={r['method']:r for r in I.csv_rows(run/'development/full_ranking.csv')}
    final={r['method']:r for r in I.csv_rows(run/'final/ranking.csv')}
    grid=I.csv_rows(run/'development/lambda_grid.csv')
    dev['uncentered_at_primary']=next(r for r in grid if r['mechanism']=='adjacent' and float(r['coefficient'])==.5)
    methods=['original_nsc','position_example','adjacent_fixed','uncentered_at_primary',
             'global_fixed','excess_fixed','reported_parameters','reference_flops']
    table=[]
    for name in methods:
        row=dict(method=name)
        for split,records in [('development',dev),('final',final)]:
            for key in ['spearman_rho','tau_b','controlled_tau_b','score_ties']:
                row[split+'_'+key]=records[name][key]
        table.append(row)
    C.write_csv(out/'table_1.csv',table)
    calibration={r['method']:r for r in I.csv_rows(run/'development/calibration.csv') if r['scope']=='full'}
    names=['adjacent_matched','global_cv2_matched','excess_matched','sparse_global_matched']
    C.write_csv(out/'table_2.csv',[dict(method=n,coefficient=calibration[n]['coefficient'],
        mean_discount=calibration[n]['train_mean_discount'],spearman_rho=dev[n]['spearman_rho'],
        net_corrected_pairs=dev[n]['net_corrections']) for n in names])
    stability=I.read_json(run/'development/stability_summary.json')
    table=[]
    for name in ['excess_fixed','excess_tuned','adjacent_tuned','global_cv2_tuned']:
        record=stability[name]['spearman_rho']
        table.append(dict(method=name,better=record['improved'],same=record['unchanged'],
                          worse=record['worsened'],mean_delta_rho=record['paired_delta']['mean']))
    C.write_csv(out/'table_3.csv',table)
    panel=C.load_panel()
    values=C.score_values(panel,C.penalties(panel,'adjacent'),.5)
    for split,number,filename in [('development',4,'full_budget_selection.csv'),('final',5,'budget_selection.csv')]:
        budgets={(int(r['parameter_cap']),int(r['k']),r['method']):r for r in I.csv_rows(run/split/filename)}
        table=[]
        for cap in [10000000,20000000,30000000,50000000]:
            for k in [1,3]:
                primary=budgets[cap,k,'excess_fixed']
                row=dict(parameter_cap=cap,k=k,eligible=primary['eligible'],oracle_ppl=primary['oracle_ppl'])
                for name in methods+['random']:
                    if split=='development' and name=='uncentered_at_primary':
                        pool=[i for i,r in enumerate(panel) if r['parameters']<=cap]
                        stats,_=C.selection_trials(pool,values,k,[r['ppl'] for r in panel],202627+cap+k,200)
                    else:
                        stats=budgets[cap,k,name]
                    for field in ['mean_best_ppl','mean_regret','sd_best_ppl']:
                        row[name+'_'+field]=stats[field]
                    if name in ['position_example','adjacent_fixed','global_fixed','uncentered_at_primary']:
                        assert float(stats['mean_best_ppl'])==float(primary['mean_best_ppl'])
                table.append(row)
        C.write_csv(out/f'table_{number}.csv',table)
    test_counts={}
    for name in ['adjacent_tests','excess_tests','evaluation_tests','source_integrity_tests']:
        text=(run/(name+'.log')).read_text(encoding='utf-8')
        match=re.search(r'Ran (\d+) tests?',text)
        assert match and re.search(r'\bOK\b',text),name
        test_counts[name]=int(match.group(1))
    ordinary=sum(test_counts[n] for n in test_counts if n!='source_integrity_tests')
    assert ordinary==39 and test_counts['source_integrity_tests']==2
    replay=I.read_json(run/'final/validation.json')
    C.write_csv(out/'table_6.csv',[
        dict(check='Method/evaluator tests',result=f'{ordinary} passed'),
        dict(check='Source-integrity tests',result='2 passed'),
        dict(check='Frozen source/input hashes',result=str(replay['frozen_source_files_verified'])+'/18 verified'),
        dict(check='Frozen method scores',result='1200/1200 replayed' if replay['all_frozen_architecture_scores_reproduced'] else 'failed'),
        dict(check='Ranking rows',result=str(replay['ranking_rows_verified'])+'/12 reproduced'),
        dict(check='Budget-selection rows',result=str(replay['budget_rows_verified'])+'/104 reproduced'),
        dict(check='Final-label access',result=f"{replay['historical_final_label_opens']} historical; {replay['original_final_label_opens']} during replay")])
    return dict(count=6,method_tests=ordinary,source_integrity_tests=2,budget_equivalence_verified=True)
