# Builds rev_tables_ablation.tex: finished adapter ablations on road traffic seed 0 (patience 10),
# next to the FiLM adapter they vary. Runs still training are listed as not finished; nothing is estimated.
import json, os
import sys, os
DS=sys.argv[3] if len(sys.argv)>3 else 'trafficd'   # optional 3rd argument: windd for the wind ablations
R=os.path.join(sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','r15_patience10'),DS)
rows=[('LT_structured_films','FiLM adapter (reference): predictor width 9, hypernet width 16, latent 8'),
 ('LT_structured_abl_hh8','Hypernet width 8'),('LT_structured_abl_hh32','Hypernet width 32'),
 ('LT_structured_abl_z4','Latent size 4'),('LT_structured_abl_z16','Latent size 16'),
 ('LT_structured_abl_H5','Predictor width 5'),('LT_structured_abl_H16','Predictor width 16'),
 ('LT_structured_abl_trmlp','Transition with a 32-unit hidden layer'),('LT_structured_ad_shift','Shift-only adapter'),
 ('LT_structured_ad_scale','Scale-only adapter'),('LT_structured_ad_film_shared','FiLM shared across layers')]
out=[r'\begin{table}[h]\centering\small',
 r'\caption{Adapter ablations on road traffic, seed 0, patience 10. Each variant changes one part of the FiLM adapter and is re-matched to about 20,800 total parameters. VRNN on this seed: test NLL 0.849. Single seed, so differences are indicative only.}',
 r'\label{tab:adapter_ablation}',r'\begin{tabular}{lrrrrrr}\toprule',
 r'Variant & Params & NLL$\downarrow$ & CRPS$\downarrow$ & MSE$\downarrow$ & Calib.\ err.$\downarrow$ & Best epoch \\\midrule']
if DS=='windd':
    rows=[('LT_structured_ad_film','FiLM adapter (reference): predictor width 9, hypernet width 16, latent 8')]+\
         [r for r in rows if r[0] in ('LT_structured_abl_z4','LT_structured_abl_z16','LT_structured_ad_shift','LT_structured_ad_scale','LT_structured_ad_film_shared')]
    vd=os.path.join(os.path.dirname(R),'windd','VRNN','seed_0','calib_test_scored.json')
    vtxt='%.3f'%json.load(open(vd))['nll_mean'] if os.path.exists(vd) else 'not available'
    out[1]=r'\caption{Adapter ablations on wind power, seed 0, patience 10. Each variant changes one part of the FiLM adapter and is re-matched to about 20,800 total parameters. VRNN on this seed: test NLL '+vtxt+'. Single seed, so differences are indicative only.}'
    out[2]=r'\label{tab:adapter_ablation_wind}'
fin=0
for m,name in rows:
    d=f'{R}/{m}/seed_0'; F=f'{d}/final_test.json'; C=f'{d}/calib_test_scored.json'
    if os.path.exists(F) and os.path.exists(C):
        F=json.load(open(F)); C=json.load(open(C)); fin+=1
        out.append(f"{name} & {F['n_params']:,} & {C['nll_mean']:.3f} & {C['crps_mean']:.3f} & {C['mse_mean']:.3f} & {C['calib_err']:.3f} & {F['best_extra_epochs']} \\\\")
        print(m, F['n_params'], round(C['nll_mean'],3))
    else:
        out.append(f"{name} & \\multicolumn{{6}}{{c}}{{not finished}} \\\\")
out+= [r'\bottomrule\end{tabular}\end{table}']
open(sys.argv[2] if len(sys.argv)>2 else 'rev_tables_ablation.tex','w').write('\n'.join(out)+'\n')
print('finished',fin-1,'ablations')
