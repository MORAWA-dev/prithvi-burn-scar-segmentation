"""Run in the Notebook 02 runtime after its training cells (via %run -i).
Reconstructs the final interactive evaluation; no training or test tuning.
"""
import matplotlib.pyplot as plt
FIG=ROOT/'figures';QGIS=ROOT/'qgis'
for d in [FIG,QGIS]:d.mkdir(exist_ok=True)
test_ds=Tiles('test')
test_rows=manifest[manifest.partition.eq('test')].reset_index(drop=True)
assert len(test_rows)==163
def loader(ds,shuffle=False):
    return DataLoader(ds,batch_size=BATCH,shuffle=shuffle,num_workers=0,pin_memory=True)
def restore_model(name):
    model=make(name)
    c=torch.load(CKPT/f'{name}_best.pt',map_location='cpu',weights_only=False)
    expected={k for k,p in model.named_parameters() if p.requires_grad}
    assert expected<=set(c['weights'])
    missing,unexpected=model.load_state_dict(c['weights'],strict=name=='unet')
    assert not unexpected and not (expected&set(missing))
    return model.eval(),c['epoch']
rows=[];records=[];examples={}
example_ids=np.linspace(0,len(test_rows)-1,3,dtype=int)
def assemble(a):return np.block([[a[0],a[1]],[a[2],a[3]]])
for name in ['unet','frozen','partial']:
    model,epoch=restore_model(name)
    scores,totals=evaluate(model,test_ds)
    rows.append(dict(model=name,best_epoch=epoch,**dict(zip(['tp','fp','fn','tn'],totals)),**scores))
    with torch.inference_mode():
        for i in tqdm(range(len(test_rows)),desc=name):
            row=test_rows.iloc[i]
            batch=[test_ds[i*4+k] for k in range(4)]
            x=torch.stack([t[0] for t in batch]).to(device)
            y=torch.stack([t[1] for t in batch]).numpy()
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=(model(x)>0).cpu().numpy()
            valid=y>=0;t=y==1
            records.append(dict(model=name,chip=i,block=row.block,tp=int((pred&t&valid).sum()),fp=int((pred&~t&valid).sum()),fn=int((~pred&t&valid).sum()),tn=int((~pred&~t&valid).sum())))
            if i in example_ids:
                p=assemble(pred).astype('uint8');r=assemble(y);p[r<0]=255;examples[i,name]=p
                with rasterio.open(WORK/row.image) as src:
                    profile=dict(driver='GTiff',height=src.height,width=src.width,count=1,dtype='uint8',crs=src.crs,transform=src.transform,nodata=255,compress='deflate',tiled=True,blockxsize=256,blockysize=256)
                with rasterio.open(QGIS/f'chip_{i}_{name}.tif','w',**profile) as dst:dst.write(p,1)
                if name=='unet':
                    with rasterio.open(QGIS/f'chip_{i}_reference.tif','w',**profile) as dst:dst.write(np.where(r<0,255,r).astype('uint8'),1)
    del model;gc.collect();torch.cuda.empty_cache()
test_results=pd.DataFrame(rows);display(test_results);test_results.to_csv(RESULTS/'03_test_metrics.csv',index=False)
per_chip=pd.DataFrame(records);per_chip.to_csv(RESULTS/'04_per_chip_metrics.csv',index=False)
cols=['tp','fp','fn','tn']
aggregate=per_chip.groupby('model')[cols].sum()
for n in aggregate.index:assert np.array_equal(aggregate.loc[n].to_numpy(),test_results.set_index('model').loc[n,cols].to_numpy())
counts=per_chip.groupby(['model','block'])[cols].sum();blocks=sorted(test_rows.block.unique());rng=np.random.default_rng(42)
def burn_iou(a):
    tp,fp,fn,tn=a;return tp/max(1,tp+fp+fn)
boot=[]
for a,b in [('frozen','unet'),('partial','unet'),('partial','frozen')]:
    A=counts.loc[a].reindex(blocks).to_numpy();B=counts.loc[b].reindex(blocks).to_numpy()
    differences=[]
    for _ in range(1000):
        i=rng.integers(0,len(blocks),len(blocks));differences.append(burn_iou(A[i].sum(0))-burn_iou(B[i].sum(0)))
    boot.append(dict(comparison=f'{a} vs {b}',delta_iou=burn_iou(A.sum(0))-burn_iou(B.sum(0)),p025=np.quantile(differences,.025),p975=np.quantile(differences,.975)))
boot=pd.DataFrame(boot);display(boot);boot.to_csv(RESULTS/'04_paired_block_bootstrap.csv',index=False)
fig,axs=plt.subplots(3,5,figsize=(18,11))
for j,i in enumerate(example_ids):
    with rasterio.open(WORK/test_rows.iloc[i].image) as src:rgb=src.read([3,2,1]).astype('float32')
    lo,hi=np.nanpercentile(rgb,[2,98]);axs[j,0].imshow(np.moveaxis(np.clip((rgb-lo)/max(hi-lo,1e-6),0,1),0,-1))
    with rasterio.open(QGIS/f'chip_{i}_reference.tif') as src:reference=src.read(1)
    axs[j,1].imshow(np.ma.masked_equal(reference,255),cmap='RdYlGn_r',vmin=0,vmax=1)
    for k,name in enumerate(['unet','frozen','partial'],2):axs[j,k].imshow(np.ma.masked_equal(examples[i,name],255),cmap='RdYlGn_r',vmin=0,vmax=1)
    for ax in axs[j]:ax.axis('off')
for ax,title in zip(axs[0],['RGB','Reference','U-Net','Frozen Prithvi','Fine-tuned Prithvi']):ax.set_title(title)
fig.tight_layout();fig.savefig(FIG/'04_segmentation_comparison.png',dpi=300,bbox_inches='tight');plt.show()
