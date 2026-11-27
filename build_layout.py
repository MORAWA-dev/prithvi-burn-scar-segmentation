"""Make QGIS project and A3 comparison layout from the recovered test GeoTIFFs."""
import os
from pathlib import Path
mac=Path('/Applications/QGIS.app/Contents/Resources/qgis')
if mac.is_dir(): os.environ.setdefault('PROJ_DATA',str(mac/'proj'))
from qgis.core import *
from qgis.PyQt.QtGui import QColor,QFont
from qgis.PyQt.QtCore import Qt
from osgeo import gdal
import numpy as np,csv
out=Path(__file__).resolve().parent/'qgis'
app=QgsApplication([],False)
if mac.is_dir(): app.setPrefixPath(str(mac),True)
app.initQgis();p=QgsProject.instance()
layout=QgsPrintLayout(p);layout.initializeDefaults();layout.setName('Held-out test burn scars');layout.pageCollection().pages()[0].setPageSize('A3',QgsLayoutItemPage.Landscape)
def place(it,x,y,w,h):
    layout.addLayoutItem(it);it.attemptMove(QgsLayoutPoint(x,y));it.attemptResize(QgsLayoutSize(w,h));return it
def label(s,x,y,w,h,size=11,bold=False):
    it=QgsLayoutItemLabel(layout);it.setText(s);it.setMargin(0)
    f=QFont('Helvetica Neue');f.setPointSizeF(size);f.setBold(bold);it.setFont(f);it.setFontColor(QColor('#173b40'));it.setVAlign(Qt.AlignVCenter);return place(it,x,y,w,h)
def swatch(x,y,c):
    it=QgsLayoutItemShape(layout);it.setShapeType(QgsLayoutItemShape.Rectangle);it.setSymbol(QgsFillSymbol.createSimple({'color':c,'outline_style':'no'}));place(it,x,y,5,5)
label('Prithvi-EO-2.0 | Burn-scar segmentation',10,6,400,12,22,True)
label('HLS Burn Scars | Three fixed held-out examples | 30 m pixels',10,20,400,9,12)
names=['reference','unet','frozen','partial']
for j,name in enumerate(['Reference','U-Net','Frozen Prithvi','Fine-tuned Prithvi']): label(name,42+j*92,32,88,8,13,True)
records={}
with (out.parent/'results/04_per_chip_metrics.csv').open() as f:
    for r in csv.DictReader(f):records[(int(r['chip']),r['model'])]=[int(r[k]) for k in ('tp','fp','fn','tn')]
for i,chip in enumerate([0,81,162]):
    y=43+i*67
    label(f'Chip {chip}',10,y+10,31,9,12,True)
    ref=None
    for j,name in enumerate(names):
        path=out/f'chip_{chip}_{name}.tif'
        ds=gdal.Open(str(path));assert ds and (ds.RasterXSize,ds.RasterYSize,ds.RasterCount)==(512,512,1)
        a=ds.ReadAsArray();assert set(np.unique(a))<={0,1,255} and ds.GetRasterBand(1).GetNoDataValue()==255
        if ref is None:ref=a;gt=ds.GetGeoTransform();wkt=ds.GetProjection()
        else:
            assert ds.GetGeoTransform()==gt and ds.GetProjection()==wkt and np.array_equal(a==255,ref==255)
            m=ref!=255;t=ref==1;q=a==1
            assert [int(z.sum()) for z in (q&t&m,q&~t&m,~q&t&m,~q&~t&m)]==records[(chip,name)]
        l=QgsRasterLayer(str(path),f'Chip {chip} | {name}');assert l.isValid() and l.crs().isValid()
        renderer=QgsPalettedRasterRenderer(l.dataProvider(),1,[QgsPalettedRasterRenderer.Class(0,QColor('#e4e9e4'),'Not burned'),QgsPalettedRasterRenderer.Class(1,QColor('#b02e35'),'Burned')]);l.setRenderer(renderer)
        p.addMapLayer(l);p.layerTreeRoot().findLayer(l.id()).setItemVisibilityChecked(False)
        it=QgsLayoutItemMap(layout);place(it,42+j*92,y,88,60);it.setCrs(l.crs());it.setLayers([l]);it.setKeepLayerSet(True);it.storeCurrentLayerStyles();it.setKeepLayerStyles(True);it.zoomToExtent(l.extent());it.setFrameEnabled(True);it.setFrameStrokeColor(QColor('#bac6c3'))
        if i==0 and j==0:
            layout.setReferenceMap(it);p.setCrs(l.crs());p.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(l.extent(),l.crs()));p.layerTreeRoot().findLayer(l.id()).setItemVisibilityChecked(True)
        if j:
            tp,fp,fn,tn=records[(chip,name)];label(f'IoU {tp/max(1,tp+fp+fn):.3f}',42+j*92,y+60,88,6,10)
swatch(10,247,'#b02e35');label('Burned',17,245,45,9);swatch(69,247,'#e4e9e4');label('Not burned',76,245,55,9)
label('Test burn IoU: U-Net 75.50% | Frozen 81.44% | Partial 82.21%',145,244,261,10,13,True)
label('163 test chips | 70 geographic blocks | 42.09 million valid pixels | 10 km separation buffer',10,258,400,9,11)
label('Examples selected by fixed index; bottom row shows failure to recover the main scar.',10,268,400,8,11)
label('Ibrahim Kabore | HLS Burn Scars (Phillips et al., 2023) | November 2026',10,281,400,8,10)
p.layoutManager().addLayout(layout);p.setFilePathStorage(Qgis.FilePathType.Relative);p.setFileName(str(out/'Prithvi_Burn_Scars.qgz'));assert p.write()
e=QgsLayoutExporter(layout);im=QgsLayoutExporter.ImageExportSettings();im.dpi=300;pdf=QgsLayoutExporter.PdfExportSettings();pdf.dpi=300
assert e.exportToImage(str(out/'Prithvi_Burn_Scars.png'),im)==QgsLayoutExporter.Success
assert e.exportToPdf(str(out/'Prithvi_Burn_Scars.pdf'),pdf)==QgsLayoutExporter.Success
print('Verified 12 rasters and 9 example confusion matrices; rendered layout')
